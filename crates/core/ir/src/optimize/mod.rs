//! The optimizer: a Kernel's computation in fewer instructions, every
//! word the same. Each rewrite is exact by construction:
//!
//! - a part taken straight out of its construction is that part; a
//!   vector rebuilt from its own components in order is the vector;
//! - an operation on literals folds where the backends' arithmetic gives
//!   one value and no failure;
//! - an `if` or a `match` on a literal is the block it takes;
//! - a pure operation repeated on the same operands in one block or an
//!   enclosing one is computed once (a memory read and a writing call are
//!   impure);
//! - an unread value is dropped, except a `put`, a writing call, a block
//!   holding one, or a name a trace shows;
//! - a call to a short function is written out in place;
//! - loop-invariant work that cannot fail moves before the loop;
//! - chains of `if`s testing one `Int` value against literals or short
//!   closed ranges collapse into one `match`;
//! - an `each` builder short enough is written out, its `Index` the
//!   element's position; a longer one holding a loop counted at run time
//!   runs as a loop carrying its array.
//!
//! Values are then renumbered in pre-order. Floats keep their order and
//! a run reports the same failure.

mod inline;
mod match_chain;
mod passes;
mod read_through;
mod simplify;
mod tables;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashSet};

use crate::{
    BinaryOp, Block, Function, Instruction, Intrinsic, Module, Op, Step, StructDef, Type, UnaryOp,
    ValueId,
};

use inline::{count_calls_slice, counts_at_run_time, inline_calls, unrolled, writes_out};
use simplify::Simplify;
use tables::{IdMap, IdSet, dense_cap};

/// Always written out where called, regardless of call count or caller size.
const TINY_INLINE_LIMIT: usize = 16;

/// A function of at most this many instructions, nested blocks counted,
/// is written out where it is called once, or several times within
/// [`INLINE_DUP_LIMIT`].
const INLINE_LIMIT: usize = 96;

/// Maximum net instruction growth (`(total_calls - 1) * callee_size`) allowed
/// across the module when writing out a non-tiny function called in more than
/// one place; beyond this, keeping the shared helper avoids compound WGSL/HLSL
/// blowup while preserving single-call inlining.
const INLINE_DUP_LIMIT: usize = 96;

/// A function taking a record or array of at least this many words is
/// written out where it is called up to [`INLINE_BIG_LIMIT`] instructions,
/// so its argument is not copied per element and its reads narrow.
const BIG_ARG_WORDS: usize = 32;
/// The most instructions of a function taking a wide argument that is
/// still written out where it is called.
const INLINE_BIG_LIMIT: usize = 224;
/// The most instructions a caller grows to by writing out non-tiny calls,
/// keeping compound shaders from exploding quadratically in driver compilers.
const INLINE_CALLER_LIMIT: usize = 640;

/// Inlining limits parameterized by target class.
#[derive(Clone, Copy)]
pub(super) struct InlineLimits {
    pub(super) tiny: usize,
    pub(super) limit: usize,
    pub(super) dup_limit: usize,
    pub(super) big_arg_words: usize,
    pub(super) big_limit: usize,
    pub(super) caller_limit: usize,
}

impl InlineLimits {
    /// Conservative shader-safe defaults keeping WGSL/HLSL compilation bounded.
    const DEFAULT: Self = Self {
        tiny: TINY_INLINE_LIMIT,
        limit: INLINE_LIMIT,
        dup_limit: INLINE_DUP_LIMIT,
        big_arg_words: BIG_ARG_WORDS,
        big_limit: INLINE_BIG_LIMIT,
        caller_limit: INLINE_CALLER_LIMIT,
    };

    /// Aggressive CPU/JIT limits: native Cranelift compiles linearly without
    /// GPU shader-driver explosion, so flattening helper functions eliminates
    /// call-stack marshaling and unlocks cross-call CSE, LICM, and SPMD SIMD.
    const CPU: Self = Self {
        tiny: 24,
        limit: 320,
        dup_limit: 512,
        big_arg_words: 16,
        big_limit: 512,
        caller_limit: 2_400,
    };
}
/// An `each` builder whose elements together hold at most this many
/// instructions, nested blocks counted, is written out element by
/// element; a longer one runs as a builder's loop (or, for a backend that
/// asks, as [`carried_builders`] writes it).
const UNROLL_LIMIT: usize = 512;

/// Optimizes every function of a module. The result computes the same
/// words and validates whenever the input does.
pub fn optimize(module: Module) -> Module {
    optimize_with(module, InlineLimits::DEFAULT)
}

/// Optimizes a module with higher CPU/JIT inlining budgets so helper calls
/// flatten into straight-line IR for native Cranelift codegen and SPMD SIMD.
/// Every rewrite remains bit-exact and preserves work accounting (`Spend`/`Look`).
pub fn optimize_for_cpu(module: Module) -> Module {
    optimize_with(module, InlineLimits::CPU)
}

fn optimize_with(module: Module, limits: InlineLimits) -> Module {
    let memories: Vec<bool> = module
        .manifest
        .inputs
        .iter()
        .map(|port| module.manifest.memories.contains(&port.name))
        .collect();
    // Narrow wide input-element arguments to addresses before writing calls
    // out, so functions taking wide input records (`Env`, `Pose`, `Solid`)
    // specialize to `Int` addresses rather than duplicating wide bodies.
    let pre_writers = crate::validate::writers(&module.functions);
    let pre_ctx = Ctx {
        structs: &module.structs,
        writers: &pre_writers,
        memories: &memories,
    };
    let functions: Vec<Function> = module
        .functions
        .into_iter()
        .map(|f| pre_ctx.function_owned(f))
        .collect();
    let entry = pre_ctx.function_owned(module.entry);
    let merge = module.merge.map(|f| pre_ctx.function_owned(f));
    let init = module.init.map(|f| pre_ctx.function_owned(f));
    let (functions, entry, merge, init) = pre_ctx.read_through(functions, entry, merge, init);
    let (functions, entry, merge, init) = crate::specialize::specialize_const_args(
        &module.structs,
        &memories,
        functions,
        entry,
        merge,
        init,
    );

    let writers = crate::validate::writers(&functions);
    let ctx = Ctx {
        structs: &module.structs,
        writers: &writers,
        memories: &memories,
    };
    // Count calls across all callers once in O(N) instead of O(F^2 * N):
    // functions precede their callers, so each function's count equals calls
    // from later functions plus entry/merge/init.
    let mut module_call_counts = vec![0usize; functions.len()];
    for (caller_idx, f) in functions.iter().enumerate() {
        count_calls_slice(&f.body, caller_idx, &mut module_call_counts);
    }
    let fn_count = module_call_counts.len();
    count_calls_slice(&entry.body, fn_count, &mut module_call_counts);
    if let Some(f) = &merge {
        count_calls_slice(&f.body, fn_count, &mut module_call_counts);
    }
    if let Some(f) = &init {
        count_calls_slice(&f.body, fn_count, &mut module_call_counts);
    }
    // Functions precede their callers, so a written-out call is already
    // optimized.
    // Whether each is short enough to write out, judged once, as it is
    // optimized.
    let mut inlined: Vec<Function> = Vec::with_capacity(functions.len());
    let mut inlinable: Vec<bool> = Vec::with_capacity(functions.len());
    let mut inlined_sizes: Vec<usize> = Vec::with_capacity(functions.len());
    for (idx, function) in functions.into_iter().enumerate() {
        let flattened = inline_calls(function, &inlined, &inlinable, &inlined_sizes, limits);
        let optimized = ctx.function_owned(flattened);
        let module_calls = module_call_counts[idx];
        let body_size = size(&optimized.body);
        let allow_dup = body_size <= limits.tiny
            || module_calls <= 1
            || module_calls.saturating_sub(1).saturating_mul(body_size) <= limits.dup_limit;
        let can_inline = allow_dup && writes_out(&optimized, body_size, &module.structs, limits);
        inlinable.push(can_inline);
        inlined_sizes.push(if can_inline { body_size } else { usize::MAX });
        inlined.push(optimized);
    }
    let entry = ctx.function_owned(inline_calls(
        entry,
        &inlined,
        &inlinable,
        &inlined_sizes,
        limits,
    ));
    let merge = merge.map(|f| {
        ctx.function_owned(inline_calls(
            f,
            &inlined,
            &inlinable,
            &inlined_sizes,
            limits,
        ))
    });
    let init = init.map(|f| {
        ctx.function_owned(inline_calls(
            f,
            &inlined,
            &inlinable,
            &inlined_sizes,
            limits,
        ))
    });
    let post_writers = crate::validate::writers(&inlined);
    let post_ctx = Ctx {
        structs: &module.structs,
        writers: &post_writers,
        memories: &memories,
    };
    let (functions, entry, merge, init) = post_ctx.read_through(inlined, entry, merge, init);
    prune(Module {
        manifest: module.manifest,
        structs: module.structs,
        functions,
        entry,
        merge,
        init,
    })
}

/// `module` with each long `each` builder that holds a loop counted at
/// run time run as a loop carrying its array, or written out element by
/// element where its element has no zero to start the array from; `None`
/// when it holds no such builder. It is for a backend whose device
/// computes such a builder wrong as a builder's loop, and takes the
/// module as it is handed one, its work accounted: the loop it makes
/// counts no work, as the builder counted none, and nothing else moves.
/// The result computes the same words and validates whenever `module`
/// does.
pub fn carried_builders(module: &Module) -> Option<Module> {
    fn holds(body: &[Instruction]) -> bool {
        body.iter().any(|instruction| {
            matches!(&instruction.op, Op::Each { count, body }
                if *count as usize * size(&body.body) > UNROLL_LIMIT
                    && counts_at_run_time(&body.body))
                || instruction.op.any_block(|block| holds(&block.body))
        })
    }
    let functions = module
        .functions
        .iter()
        .chain(std::iter::once(&module.entry))
        .chain(&module.merge)
        .chain(&module.init);
    if !functions.clone().any(|function| holds(&function.body)) {
        return None;
    }
    let carried = |function: &Function| {
        let mut next = highest(&function.body).saturating_add(1);
        renumbered(Function {
            body: unrolled(&function.body, &module.structs, &mut next, true),
            ..function.clone()
        })
    };
    Some(Module {
        manifest: module.manifest.clone(),
        structs: module.structs.clone(),
        functions: module.functions.iter().map(carried).collect(),
        entry: carried(&module.entry),
        merge: module.merge.as_ref().map(carried),
        init: module.init.as_ref().map(carried),
    })
}

/// Shared module context passed across per-function optimizer passes.
pub(crate) struct Ctx<'a> {
    pub(crate) structs: &'a [StructDef],
    pub(crate) writers: &'a [bool],
    pub(crate) memories: &'a [bool],
}

impl Ctx<'_> {
    pub(crate) fn function(&self, function: &Function) -> Function {
        self.function_owned(function.clone())
    }

    pub(crate) fn function_owned(&self, function: Function) -> Function {
        let Function {
            name,
            args,
            body,
            results,
            bindings,
        } = function;
        // Short builders are written out first, so their positions fold.
        let body = if has_each(&body) {
            let mut next = highest(&body).saturating_add(1);
            unrolled(&body, self.structs, &mut next, false)
        } else {
            body
        };
        // Short-circuits fold first, so a loop may lift what they compute.
        let body = if has_if(&body) {
            self.folded(body)
        } else {
            body
        };
        let body = if has_loop_or_each(&body) {
            self.hoisted(body)
        } else {
            body
        };
        let (body, narrowed) = if self.has_narrowable_read(&body) {
            self.narrowed(body)
        } else {
            (body, HashSet::new())
        };
        // A narrowed-away read loses its binding name, so a trace shows
        // only work the Kernel does.
        let bindings: Vec<(ValueId, String)> = if narrowed.is_empty() {
            bindings
        } else {
            bindings
                .into_iter()
                .filter(|(id, _)| !narrowed.contains(&id.0))
                .collect()
        };
        let cap = dense_cap(&body);
        let mut pass = Simplify::new(self, cap);
        let body = pass.block(body);
        let results: Vec<ValueId> = results.into_iter().map(|id| pass.map(id)).collect();
        let bindings: Vec<(ValueId, String)> = bindings
            .into_iter()
            .map(|(id, name)| (pass.map(id), name))
            .collect();
        let bound: HashSet<u32> = bindings.iter().map(|(id, _)| id.0).collect();
        let body = if has_if(&body) {
            match_chain::matched(body, &bound, cap)
        } else {
            body
        };
        let (body, results, bindings, narrowed_branches) =
            crate::specialize::narrow_branch_structs(self.structs, body, results, bindings, &bound);
        let (body, results, bindings, sweep_cap) = if narrowed_branches {
            let (body, narrowed2) = if self.has_narrowable_read(&body) {
                self.narrowed(body)
            } else {
                (body, HashSet::new())
            };
            let bindings: Vec<(ValueId, String)> = if narrowed2.is_empty() {
                bindings
            } else {
                bindings
                    .into_iter()
                    .filter(|(id, _)| !narrowed2.contains(&id.0))
                    .collect()
            };
            let cap2 = dense_cap(&body);
            let mut pass2 = Simplify::new(self, cap2);
            let body = pass2.block(body);
            let results: Vec<ValueId> = results.into_iter().map(|id| pass2.map(id)).collect();
            let bindings: Vec<(ValueId, String)> = bindings
                .into_iter()
                .map(|(id, name)| (pass2.map(id), name))
                .collect();
            (body, results, bindings, cap2)
        } else {
            (body, results, bindings, cap)
        };
        // Dead values go; what a result, a binding or an effect needs stays.
        let mut used = IdSet::new(sweep_cap);
        for id in results.iter().chain(bindings.iter().map(|(id, _)| id)) {
            used.insert(id.0);
        }
        let mut body = self.sweep(body, &mut used);
        // After dead whole loads are swept, any remaining `Op::Part` whose
        // parent `Op::At`/`Op::Sample`/`Op::Part` survived in a dominating
        // scope can extract directly from that live value instead of re-reading
        // the storage buffer.
        self.reuse_live_loads(&mut body);
        // Pre-order numbering again, mutating in place without cloning Ops.
        let mut renumber = Renumber::new(sweep_cap);
        renumber.block(&mut body);
        Function {
            name,
            args,
            body,
            results: results.into_iter().map(|id| renumber.map(id)).collect(),
            bindings: bindings
                .into_iter()
                .filter_map(|(id, name)| renumber.get(id.0).map(|new| (ValueId(new), name)))
                .collect(),
        }
    }
}

fn renumber_calls(body: &mut [Instruction], to: &[u32]) {
    for instruction in body {
        match &mut instruction.op {
            Op::Call(callee, _) => *callee = to[*callee as usize],
            op => op.for_each_block_mut(|block| renumber_calls(&mut block.body, to)),
        }
    }
}

/// The functions ordered so each comes after those it calls, the first
/// written first where they are free to be, and every call, the entry
/// points' too, renumbered to match.
pub(crate) fn callees_first(
    functions: Vec<Function>,
    points: Vec<Function>,
) -> (Vec<Function>, Vec<Function>) {
    fn callees(body: &[Instruction], out: &mut Vec<u32>) {
        for instruction in body {
            if let Op::Call(callee, _) = &instruction.op {
                out.push(*callee);
            }
            instruction
                .op
                .for_each_block(|block| callees(&block.body, out));
        }
    }
    fn visit(index: usize, functions: &[Function], placed: &mut Vec<bool>, order: &mut Vec<usize>) {
        if placed[index] {
            return;
        }
        placed[index] = true;
        let mut called = Vec::new();
        callees(&functions[index].body, &mut called);
        for callee in called {
            visit(callee as usize, functions, placed, order);
        }
        order.push(index);
    }
    let mut placed = vec![false; functions.len()];
    let mut order = Vec::with_capacity(functions.len());
    for index in 0..functions.len() {
        visit(index, &functions, &mut placed, &mut order);
    }
    let mut to = vec![0u32; functions.len()];
    for (new, old) in order.iter().enumerate() {
        to[*old] = new as u32;
    }
    let mut slots: Vec<Option<Function>> = functions.into_iter().map(Some).collect();
    let mut ordered: Vec<Function> = order
        .iter()
        .map(|old| slots[*old].take().expect("each once"))
        .collect();
    for function in &mut ordered {
        renumber_calls(&mut function.body, &to);
    }
    let points = points
        .into_iter()
        .map(|mut point| {
            renumber_calls(&mut point.body, &to);
            point
        })
        .collect();
    (ordered, points)
}

/// The module without the functions its entry points never reach, so an
/// unused document helper neither decides what devices take it nor is
/// emitted. The rest keep their order.
fn prune(mut module: Module) -> Module {
    fn calls(body: &[Instruction], found: &mut [bool]) {
        for instruction in body {
            match &instruction.op {
                Op::Call(callee, _) => found[*callee as usize] = true,
                op => op.for_each_block(|block| calls(&block.body, found)),
            }
        }
    }
    let count = module.functions.len();
    let mut used = vec![false; count];
    calls(&module.entry.body, &mut used);
    for function in module.merge.iter().chain(module.init.iter()) {
        calls(&function.body, &mut used);
    }
    // Callees precede callers, so one backward pass finds every use.
    for index in (0..count).rev() {
        if used[index] {
            calls(&module.functions[index].body, &mut used);
        }
    }
    if used.iter().all(|&u| u) {
        return module;
    }
    let mut to = vec![u32::MAX; count];
    let mut kept = 0u32;
    for (index, &u) in used.iter().enumerate() {
        if u {
            to[index] = kept;
            kept += 1;
        }
    }
    let functions = std::mem::take(&mut module.functions);
    module.functions = functions
        .into_iter()
        .zip(&used)
        .filter(|(_, u)| **u)
        .map(|(mut function, _)| {
            renumber_calls(&mut function.body, &to);
            function
        })
        .collect();
    renumber_calls(&mut module.entry.body, &to);
    for function in module.merge.iter_mut().chain(module.init.iter_mut()) {
        renumber_calls(&mut function.body, &to);
    }
    module
}

/// How many instructions a body holds, nested blocks counted.
pub(crate) fn size(body: &[Instruction]) -> usize {
    let mut total = body.len();
    for instruction in body {
        instruction
            .op
            .for_each_block(|block| total += size(&block.body));
    }
    total
}

/// The greatest value id a body defines, nested blocks counted.
pub(crate) fn highest(body: &[Instruction]) -> u32 {
    let mut max_id = 0u32;
    for instruction in body {
        max_id = max_id.max(instruction.id.0);
        instruction
            .op
            .for_each_block(|block| max_id = max_id.max(highest(&block.body)));
    }
    max_id
}

/// Whether `body` contains any `Op::Each` at any nesting depth.
fn has_each(body: &[Instruction]) -> bool {
    body.iter().any(|instruction| {
        matches!(instruction.op, Op::Each { .. })
            || instruction.op.any_block(|block| has_each(&block.body))
    })
}

/// Whether `body` contains any `Op::If` at any nesting depth.
fn has_if(body: &[Instruction]) -> bool {
    body.iter().any(|instruction| {
        matches!(instruction.op, Op::If { .. })
            || instruction.op.any_block(|block| has_if(&block.body))
    })
}

/// Whether `body` contains any `Op::Loop` or `Op::Each` at any nesting depth.
fn has_loop_or_each(body: &[Instruction]) -> bool {
    body.iter().any(|instruction| {
        matches!(instruction.op, Op::Loop { .. } | Op::Each { .. })
            || instruction
                .op
                .any_block(|block| has_loop_or_each(&block.body))
    })
}

/// Whether an operation can fail: signed integer negation/arithmetic
/// overflows and signed/unsigned integer division or remainder by zero.
/// Floats never fail; bitwise, shift, comparison, conversion, min/max/clamp
/// ops, and Field reads are clamped or total.
pub(crate) fn can_fail(ty: Type, op: &Op) -> bool {
    match op {
        Op::Unary(UnaryOp::Neg, _) => ty.is_int_kind(),
        Op::Binary(
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem,
            _,
            _,
        ) => ty.is_int_kind(),
        Op::Intrinsic(Intrinsic::Udiv | Intrinsic::Urem, _) => true,
        _ => false,
    }
}

/// The values an operation reads, blocks aside.
pub(crate) fn operands(op: &Op) -> Vec<ValueId> {
    let mut out = Vec::new();
    op.for_each_operand(|id| out.push(id));
    out
}

/// Renames an operation's operands, blocks aside.
fn rename(op: &mut Op, map: &dyn Fn(ValueId) -> ValueId) {
    match op {
        Op::Unary(_, a) => *a = map(*a),
        Op::Binary(_, a, b) => {
            *a = map(*a);
            *b = map(*b);
        }
        Op::Construct(parts) => {
            for part in parts {
                *part = map(*part);
            }
        }
        Op::Extract(source, _) => *source = map(*source),
        Op::Subscript(array, index) => {
            *array = map(*array);
            *index = map(*index);
        }
        Op::Call(_, args) | Op::Intrinsic(_, args) => {
            for arg in args {
                *arg = map(*arg);
            }
        }
        Op::At(_, at)
        | Op::AtLinear(_, at)
        | Op::Key(at)
        | Op::Typed(at)
        | Op::Button(at)
        | Op::Stick(at) => *at = map(*at),
        Op::AtFiltered { at, lod, grad, .. } => {
            *at = map(*at);
            if let Some(l) = lod {
                *l = map(*l);
            }
            if let Some((dx, dy)) = grad {
                *dx = map(*dx);
                *dy = map(*dy);
            }
        }
        Op::Part { at, path, .. } => {
            if let Some(at) = at {
                *at = map(*at);
            }
            for step in path {
                if let Step::Index(index) = step {
                    *index = map(*index);
                }
            }
        }
        Op::Put(_, address, value) | Op::Exchange(address, value) => {
            *address = map(*address);
            *value = map(*value);
        }
        Op::Spend(counted) | Op::Emit(counted) => *counted = map(*counted),
        _ => {}
    }
}

fn renumber_function(mut function: Function) -> (Function, Renumber) {
    let cap = dense_cap(&function.body);
    let mut renumber = Renumber::new(cap);
    renumber.block(&mut function.body);
    for id in &mut function.results {
        *id = renumber.map(*id);
    }
    for (id, _) in &mut function.bindings {
        *id = renumber.map(*id);
    }
    (function, renumber)
}

/// A function numbered again in pre-order, its operands following, as
/// [`validate`](crate::validate) asks: for a pass that adds instructions or
/// takes them away.
pub fn renumbered(function: Function) -> Function {
    renumber_function(function).0
}

/// [`renumbered`], and each kept instruction's old id with its new one.
pub(crate) fn renumbered_from(function: Function) -> (Function, BTreeMap<u32, u32>) {
    let (function, renumber) = renumber_function(function);
    (function, renumber.ids.into_btree_map())
}

/// Pre-order numbering of the kept instructions, mutating in place without
/// cloning `Op` trees.
struct Renumber {
    ids: IdMap,
    next: u32,
}

impl Renumber {
    fn new(cap: usize) -> Self {
        Self {
            ids: IdMap::new(cap),
            next: 0,
        }
    }

    #[inline]
    fn get(&self, old: u32) -> Option<u32> {
        self.ids.get(old)
    }

    #[inline]
    fn map(&self, id: ValueId) -> ValueId {
        ValueId(self.ids.get(id.0).unwrap_or(id.0))
    }

    fn block(&mut self, instructions: &mut [Instruction]) {
        for instruction in instructions {
            let id = ValueId(self.next);
            self.next += 1;
            self.ids.insert(instruction.id.0, id.0);
            instruction.id = id;
            match &mut instruction.op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    *condition = self.map(*condition);
                    self.nested(then);
                    self.nested(otherwise);
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    *scrutinee = self.map(*scrutinee);
                    for (_, block) in arms {
                        self.nested(block);
                    }
                    self.nested(otherwise);
                }
                Op::Loop {
                    bound,
                    init,
                    until,
                    body,
                    ..
                } => {
                    if let Some(bound) = bound {
                        *bound = self.map(*bound);
                    }
                    *init = self.map(*init);
                    if let Some(until) = until {
                        self.nested(until);
                    }
                    self.nested(body);
                }
                Op::Each { body, .. } => self.nested(body),
                other => rename(other, &|v| self.map(v)),
            }
        }
    }

    fn nested(&mut self, block: &mut Block) {
        self.block(&mut block.body);
        block.result = self.map(block.result);
    }
}
