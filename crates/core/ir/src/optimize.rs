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

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::{
    BinaryOp, Block, Function, Instruction, Intrinsic, Module, Op, Step, StructDef, Type, UnaryOp,
    Value, ValueId,
};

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
/// An `each` builder whose elements together hold at most this many
/// instructions, nested blocks counted, is written out element by
/// element; a longer one runs as a builder's loop (or, for a backend that
/// asks, as [`carried_builders`] writes it).
const UNROLL_LIMIT: usize = 512;

/// Optimizes every function of a module. The result computes the same
/// words and validates whenever the input does.
pub fn optimize(module: Module) -> Module {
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
        count_calls_below(&f.body, caller_idx, &mut module_call_counts);
    }
    count_calls_vec(&entry.body, &mut module_call_counts);
    if let Some(f) = &merge {
        count_calls_vec(&f.body, &mut module_call_counts);
    }
    if let Some(f) = &init {
        count_calls_vec(&f.body, &mut module_call_counts);
    }
    // Functions precede their callers, so a written-out call is already
    // optimized.
    // Whether each is short enough to write out, judged once, as it is
    // optimized.
    let mut inlined: Vec<Function> = Vec::with_capacity(functions.len());
    let mut inlinable: Vec<bool> = Vec::with_capacity(functions.len());
    let mut inlined_sizes: Vec<usize> = Vec::with_capacity(functions.len());
    for (idx, function) in functions.into_iter().enumerate() {
        let flattened = inline_calls(function, &inlined, &inlinable, &inlined_sizes);
        let optimized = ctx.function_owned(flattened);
        let module_calls = module_call_counts[idx];
        let body_size = size(&optimized.body);
        let allow_dup = body_size <= TINY_INLINE_LIMIT
            || module_calls <= 1
            || module_calls.saturating_sub(1).saturating_mul(body_size) <= INLINE_DUP_LIMIT;
        let can_inline = allow_dup && writes_out(&optimized, body_size, &module.structs);
        inlinable.push(can_inline);
        inlined_sizes.push(if can_inline { body_size } else { usize::MAX });
        inlined.push(optimized);
    }
    let entry = ctx.function_owned(inline_calls(entry, &inlined, &inlinable, &inlined_sizes));
    let merge =
        merge.map(|f| ctx.function_owned(inline_calls(f, &inlined, &inlinable, &inlined_sizes)));
    let init =
        init.map(|f| ctx.function_owned(inline_calls(f, &inlined, &inlinable, &inlined_sizes)));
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

// ---------------------------------------------------------------- arguments read where they are

/// A value a function's argument leads to: the argument's read (`root`)
/// and the way from it.
#[derive(Clone)]
struct Lead {
    root: u32,
    path: Vec<Step>,
}

/// Every value a function's argument `k` leads to by fields and
/// elements, if the argument itself is used only so or handed whole to
/// calls (returned as those calls, callee and place); `None` when it is
/// wanted whole otherwise.
/// What an argument leads to, and the calls it is handed to whole.
type Leads = (HashMap<u32, Lead>, Vec<(u32, usize)>);

fn leads_of(function: &Function, k: u32) -> Option<Leads> {
    fn walk(body: &[Instruction], k: u32, leads: &mut HashMap<u32, Lead>) {
        for instruction in body {
            let lead = match &instruction.op {
                Op::Arg(i) if *i == k => Some(Lead {
                    root: instruction.id.0,
                    path: Vec::new(),
                }),
                Op::Extract(source, field) => leads.get(&source.0).map(|l| {
                    let mut path = l.path.clone();
                    path.push(Step::Field(*field));
                    Lead { root: l.root, path }
                }),
                Op::Subscript(source, index) => leads.get(&source.0).map(|l| {
                    let mut path = l.path.clone();
                    path.push(Step::Index(*index));
                    Lead { root: l.root, path }
                }),
                _ => None,
            };
            if let Some(lead) = lead {
                leads.insert(instruction.id.0, lead);
            }
            instruction
                .op
                .for_each_block(|block| walk(&block.body, k, leads));
        }
    }
    let mut leads = HashMap::new();
    walk(&function.body, k, &mut leads);
    let roots: HashSet<u32> = leads
        .iter()
        .filter(|(_, l)| l.path.is_empty())
        .map(|(id, _)| *id)
        .collect();
    if roots.is_empty() {
        return None;
    }
    // A root is used only to take parts out of, or handed whole to a call.
    fn check(body: &[Instruction], roots: &HashSet<u32>, calls: &mut Vec<(u32, usize)>) -> bool {
        for instruction in body {
            let ok = match &instruction.op {
                Op::Extract(_, _) => true,
                Op::Subscript(_, index) => !roots.contains(&index.0),
                Op::Call(callee, args) => {
                    for (place, arg) in args.iter().enumerate() {
                        if roots.contains(&arg.0) {
                            calls.push((*callee, place));
                        }
                    }
                    true
                }
                Op::If { condition, .. } => !roots.contains(&condition.0),
                Op::Match { scrutinee, .. } => !roots.contains(&scrutinee.0),
                Op::Loop { init, bound, .. } => {
                    !roots.contains(&init.0) && !bound.is_some_and(|b| roots.contains(&b.0))
                }
                other => !other.any_operand(|o| roots.contains(&o.0)),
            };
            if !ok {
                return false;
            }
            if instruction.op.any_block(|block| {
                roots.contains(&block.result.0) || !check(&block.body, roots, calls)
            }) {
                return false;
            }
        }
        true
    }
    let mut calls = Vec::new();
    let fine = check(&function.body, &roots, &mut calls)
        && !function.results.iter().any(|id| roots.contains(&id.0));
    fine.then_some((leads, calls))
}

/// An input read at an address, whole or a part of it by fields: the
/// input, the address and the fields.
type ElementRead = (u32, ValueId, Vec<u32>);

/// The functions made reading an argument where it lies, by what they
/// were made from: the function, the argument, the input, the address's
/// type and the fields from the input's element to the argument.
type Made = HashMap<(u32, u32, u32, Type, Vec<u32>), u32>;

impl Ctx<'_> {
    /// Whether a function's argument `k`, a record or array of at least
    /// [`BIG_ARG_WORDS`] words, can be read where it lies: it is only taken
    /// apart, or handed whole to functions that can read it so too.
    fn reads_through(
        &self,
        functions: &[Function],
        g: u32,
        k: u32,
        seen: &mut HashMap<(u32, u32), bool>,
    ) -> bool {
        if let Some(known) = seen.get(&(g, k)) {
            return *known;
        }
        let function = &functions[g as usize];
        let wide = function
            .args
            .get(k as usize)
            .is_some_and(|ty| crate::words(self.structs, *ty) >= BIG_ARG_WORDS);
        let answer = wide
            && !self.writers.get(g as usize).copied().unwrap_or(false)
            && leads_of(function, k).is_some_and(|(_, calls)| {
                calls.iter().all(|(callee, place)| {
                    self.reads_through(functions, *callee, *place as u32, seen)
                })
            });
        seen.insert((g, k), answer);
        answer
    }

    /// `g` with its argument `k` an address of `input`, of type `address`,
    /// the argument the part of its element `base` names (its fields,
    /// outermost first; none for the whole element), every part of it read
    /// there; made once, appended to `functions`.
    #[allow(clippy::too_many_arguments)]
    fn made_reading(
        &self,
        functions: &mut Vec<Function>,
        made: &mut Made,
        g: u32,
        k: u32,
        input: u32,
        address: Type,
        base: &[u32],
    ) -> u32 {
        if let Some(index) = made.get(&(g, k, input, address, base.to_vec())) {
            return *index;
        }
        let original = functions[g as usize].clone();
        let (leads, _) = leads_of(&original, k).expect("judged readable through");
        let mut body = original.body.clone();
        self.rewrite(&mut body, &leads, functions, made, input, address, base);
        let mut args = original.args.clone();
        args[k as usize] = address;
        let index = functions.len() as u32;
        functions.push(Function {
            name: format!("{}~{k}", original.name),
            args,
            body,
            results: original.results.clone(),
            bindings: original.bindings.clone(),
        });
        made.insert((g, k, input, address, base.to_vec()), index);
        index
    }

    #[allow(clippy::too_many_arguments)]
    fn rewrite(
        &self,
        body: &mut [Instruction],
        leads: &HashMap<u32, Lead>,
        functions: &mut Vec<Function>,
        made: &mut Made,
        input: u32,
        address: Type,
        base: &[u32],
    ) {
        for instruction in body.iter_mut() {
            if let Some(lead) = leads.get(&instruction.id.0) {
                if lead.path.is_empty() {
                    instruction.ty = address;
                } else {
                    let mut path: Vec<Step> = base.iter().map(|f| Step::Field(*f)).collect();
                    path.extend(lead.path.iter().copied());
                    instruction.op = Op::Part {
                        input,
                        at: Some(ValueId(lead.root)),
                        path,
                    };
                }
            }
            if let Op::Call(callee, args) = &instruction.op {
                let mut callee = *callee;
                for (place, arg) in args.iter().enumerate() {
                    if leads.get(&arg.0).is_some_and(|l| l.path.is_empty()) {
                        callee = self.made_reading(
                            functions,
                            made,
                            callee,
                            place as u32,
                            input,
                            address,
                            base,
                        );
                    }
                }
                instruction.op = Op::Call(callee, args.clone());
            }
            instruction.op.for_each_block_mut(|block| {
                self.rewrite(
                    &mut block.body,
                    leads,
                    functions,
                    made,
                    input,
                    address,
                    base,
                );
            });
        }
    }

    /// Calls handing a function a whole input element it only takes apart
    /// hand it the element's address instead, to a function made to read
    /// the parts there (`made_reading`): no Kernel holds a wide element
    /// as a value only to pass it on. Returns the functions, made ones
    /// among them, callees first, and the entry points.
    fn read_through(
        &self,
        functions: Vec<Function>,
        entry: Function,
        merge: Option<Function>,
        init: Option<Function>,
    ) -> (Vec<Function>, Function, Option<Function>, Option<Function>) {
        let count = functions.len();
        let mut functions = functions;
        let mut made: Made = HashMap::new();
        let mut touched: HashSet<usize> = HashSet::new();
        for index in 0..count {
            let mut body = std::mem::take(&mut functions[index].body);
            let args = functions[index].args.clone();
            if self.redirect(&mut body, &args, &mut functions, &mut made) {
                touched.insert(index);
            }
            functions[index].body = body;
        }
        let mut points: Vec<(Function, bool)> = Vec::new();
        for mut point in std::iter::once(entry)
            .chain(merge.clone())
            .chain(init.clone())
        {
            let mut body = std::mem::take(&mut point.body);
            let args = point.args.clone();
            let changed = self.redirect(&mut body, &args, &mut functions, &mut made);
            point.body = body;
            points.push((point, changed));
        }
        let points: Vec<Function> = points
            .into_iter()
            .map(|(point, changed)| {
                if changed {
                    self.function(&point)
                } else {
                    point
                }
            })
            .collect();
        if made.is_empty() {
            let mut points = points.into_iter();
            let entry = points.next().expect("an entry");
            let merge = merge.map(|_| points.next().expect("the merge"));
            let init = init.map(|_| points.next().expect("the init"));
            return (functions, entry, merge, init);
        }
        for (index, function) in functions.iter_mut().enumerate() {
            if index >= count || touched.contains(&index) {
                *function = self.function(function);
            }
        }
        let (functions, mut points) = callees_first(functions, points);
        let entry = points.remove(0);
        let merge = merge.map(|_| points.remove(0));
        let init = init.map(|_| points.remove(0));
        (functions, entry, merge, init)
    }

    /// A body's calls handed a whole element of an input read at an
    /// address, to a function that only takes it apart, redirected to one
    /// made to read the parts there; whether any was.
    fn redirect(
        &self,
        body: &mut [Instruction],
        args: &[Type],
        functions: &mut Vec<Function>,
        made: &mut Made,
    ) -> bool {
        let mut types: HashMap<u32, Type> = HashMap::new();
        let mut reads: HashMap<u32, ElementRead> = HashMap::new();
        fn scan(
            body: &[Instruction],
            memories: &[bool],
            types: &mut HashMap<u32, Type>,
            reads: &mut HashMap<u32, ElementRead>,
        ) {
            for instruction in body {
                types.insert(instruction.id.0, instruction.ty);
                let outside = |input: u32| !memories.get(input as usize).copied().unwrap_or(true);
                match &instruction.op {
                    Op::At(input, at) if outside(*input) => {
                        reads.insert(instruction.id.0, (*input, *at, Vec::new()));
                    }
                    // A part of an element at an address, by fields alone:
                    // read where it lies as the whole element is.
                    Op::Part {
                        input,
                        at: Some(at),
                        path,
                    } if outside(*input) => {
                        let fields: Option<Vec<u32>> = path
                            .iter()
                            .map(|step| match step {
                                Step::Field(f) => Some(*f),
                                Step::Index(_) => None,
                            })
                            .collect();
                        if let Some(fields) = fields {
                            reads.insert(instruction.id.0, (*input, *at, fields));
                        }
                    }
                    _ => {}
                }
                instruction
                    .op
                    .for_each_block(|block| scan(&block.body, memories, types, reads));
            }
        }
        scan(body, self.memories, &mut types, &mut reads);
        let _ = args;
        if reads.is_empty() {
            return false;
        }
        let mut changed = false;
        self.redirect_body(body, &types, &reads, functions, made, &mut changed);
        changed
    }

    fn redirect_body(
        &self,
        body: &mut [Instruction],
        types: &HashMap<u32, Type>,
        reads: &HashMap<u32, ElementRead>,
        functions: &mut Vec<Function>,
        made: &mut Made,
        changed: &mut bool,
    ) {
        for instruction in body.iter_mut() {
            if let Op::Call(callee, args) = &instruction.op {
                let mut callee = *callee;
                let mut args = args.clone();
                for (place, arg) in args.iter_mut().enumerate() {
                    let Some((input, at, base)) = reads.get(&arg.0).cloned() else {
                        continue;
                    };
                    let mut seen = HashMap::new();
                    if !self.reads_through(functions, callee, place as u32, &mut seen) {
                        continue;
                    }
                    let address = types.get(&at.0).copied().unwrap_or(Type::Int);
                    callee = self.made_reading(
                        functions,
                        made,
                        callee,
                        place as u32,
                        input,
                        address,
                        &base,
                    );
                    *arg = at;
                    *changed = true;
                }
                instruction.op = Op::Call(callee, args);
            }
            instruction.op.for_each_block_mut(|block| {
                self.redirect_body(&mut block.body, types, reads, functions, made, changed);
            });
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
    fn renumber(body: &mut [Instruction], to: &[u32]) {
        for instruction in body {
            if let Op::Call(callee, _) = &mut instruction.op {
                *callee = to[*callee as usize];
            }
            instruction
                .op
                .for_each_block_mut(|block| renumber(&mut block.body, to));
        }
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
        renumber(&mut function.body, &to);
    }
    let points = points
        .into_iter()
        .map(|mut point| {
            renumber(&mut point.body, &to);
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
    fn renumber(body: &mut [Instruction], to: &[u32]) {
        for instruction in body {
            match &mut instruction.op {
                Op::Call(callee, _) => *callee = to[*callee as usize],
                op => op.for_each_block_mut(|block| renumber(&mut block.body, to)),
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
            renumber(&mut function.body, &to);
            function
        })
        .collect();
    renumber(&mut module.entry.body, &to);
    for function in module.merge.iter_mut().chain(module.init.iter_mut()) {
        renumber(&mut function.body, &to);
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

/// `body` with each short `each` builder written out, innermost first:
/// its body once per element under fresh ids, the body's own `Index`
/// that element's position, and the array built from the elements.
///
/// With `carry`, only the long builders that hold a loop counted at run
/// time are rewritten: each as a loop carrying its array, or written out
/// where its element has no zero ([`carried_builders`]).
fn unrolled(
    body: &[Instruction],
    structs: &[StructDef],
    next: &mut u32,
    carry: bool,
) -> Vec<Instruction> {
    let mut out = Vec::with_capacity(body.len());
    for instruction in body {
        let mut instruction = instruction.clone();
        instruction.op.for_each_block_mut(|block| {
            block.body = unrolled(&block.body, structs, next, carry);
        });
        let long_and_timed = |count: u32, body: &Block| {
            count as usize * size(&body.body) > UNROLL_LIMIT && counts_at_run_time(&body.body)
        };
        match &instruction.op {
            Op::Each { count, body }
                if carry
                    && long_and_timed(*count, body)
                    && carried_loop(&instruction, *count, body, structs, next, &mut out) => {}
            Op::Each { count, body }
                if match carry {
                    true => long_and_timed(*count, body),
                    false => *count as usize * size(&body.body) <= UNROLL_LIMIT,
                } =>
            {
                let mut elements = Vec::with_capacity(*count as usize);
                for position in 0..*count {
                    let mut ids = HashMap::new();
                    out.extend(copied(&body.body, position as i32, true, &mut ids, next));
                    elements.push(*ids.get(&body.result.0).unwrap_or(&body.result));
                }
                out.push(Instruction {
                    id: instruction.id,
                    ty: instruction.ty,
                    op: Op::Construct(elements),
                });
            }
            _ => out.push(instruction),
        }
    }
    out
}

/// Whether a block holds a loop whose count is read at run time.
fn counts_at_run_time(body: &[Instruction]) -> bool {
    body.iter().any(|instruction| {
        matches!(instruction.op, Op::Loop { bound: Some(_), .. })
            || instruction
                .op
                .any_block(|block| counts_at_run_time(&block.body))
    })
}

/// `builder`, an `each` of `count` elements, as a loop carrying its
/// array: the body once a turn, its element taking the turn's place, the
/// rest kept. The enclosing loop's value, which the body read as
/// `Carried`, is read before it. False, writing nothing, for an element
/// with no zero to start the array from.
fn carried_loop(
    builder: &Instruction,
    count: u32,
    body: &Block,
    structs: &[StructDef],
    next: &mut u32,
    out: &mut Vec<Instruction>,
) -> bool {
    let fresh = |next: &mut u32| {
        let id = ValueId(*next);
        *next += 1;
        id
    };
    let Type::Struct(index) = builder.ty else {
        return false;
    };
    let Some(element) = structs.get(index as usize).and_then(|def| def.element) else {
        return false;
    };
    let mut before = Vec::new();
    let mark = *next;
    let Some(zero) = zero_of(element, structs, next, &mut before) else {
        *next = mark;
        return false;
    };
    let init = fresh(next);
    before.push(Instruction {
        id: init,
        ty: builder.ty,
        op: Op::Construct(vec![zero; count as usize]),
    });
    let outer = fresh(next);
    let mut outer_ty = None;
    let mut map = HashMap::new();
    let mut turn = rehoisted(&body.body, true, outer, &mut map, &mut outer_ty);
    if let Some(ty) = outer_ty {
        before.push(Instruction {
            id: outer,
            ty,
            op: Op::Carried,
        });
    }
    let made = *map.get(&body.result.0).unwrap_or(&body.result);
    let index = fresh(next);
    turn.push(Instruction {
        id: index,
        ty: Type::Int,
        op: Op::Index,
    });
    let held = fresh(next);
    turn.push(Instruction {
        id: held,
        ty: builder.ty,
        op: Op::Carried,
    });
    let mut parts = Vec::with_capacity(count as usize);
    for place in 0..count {
        let at = fresh(next);
        turn.push(Instruction {
            id: at,
            ty: Type::Int,
            op: Op::Const(Value::Int(place as i32)),
        });
        let here = fresh(next);
        turn.push(Instruction {
            id: here,
            ty: Type::Bool,
            op: Op::Binary(BinaryOp::Equal, index, at),
        });
        let kept = fresh(next);
        let part = fresh(next);
        turn.push(Instruction {
            id: part,
            ty: element,
            op: Op::If {
                condition: here,
                then: Block {
                    body: Vec::new(),
                    result: made,
                },
                otherwise: Block {
                    body: vec![Instruction {
                        id: kept,
                        ty: element,
                        op: Op::Extract(held, place),
                    }],
                    result: kept,
                },
            },
        });
        parts.push(part);
    }
    let array = fresh(next);
    turn.push(Instruction {
        id: array,
        ty: builder.ty,
        op: Op::Construct(parts),
    });
    out.extend(before);
    out.push(Instruction {
        id: builder.id,
        ty: builder.ty,
        op: Op::Loop {
            count,
            bound: None,
            init,
            until: None,
            body: Block {
                body: turn,
                result: array,
            },
        },
    });
    true
}

/// `body` with its own `Carried` (outside any loop in it) read as
/// `outer`, whose type is recorded; uses of them renamed.
fn rehoisted(
    body: &[Instruction],
    own: bool,
    outer: ValueId,
    map: &mut HashMap<u32, ValueId>,
    outer_ty: &mut Option<Type>,
) -> Vec<Instruction> {
    let mut out = Vec::with_capacity(body.len());
    for instruction in body {
        if own && matches!(instruction.op, Op::Carried) {
            *outer_ty = Some(instruction.ty);
            map.insert(instruction.id.0, outer);
            continue;
        }
        let named = map.clone();
        let renamed = |id: ValueId| *named.get(&id.0).unwrap_or(&id);
        let mut op = instruction.op.clone();
        match &mut op {
            Op::If { condition, .. } => *condition = renamed(*condition),
            Op::Match { scrutinee, .. } => *scrutinee = renamed(*scrutinee),
            Op::Loop { init, bound, .. } => {
                *init = renamed(*init);
                if let Some(bound) = bound {
                    *bound = renamed(*bound);
                }
            }
            other => rename(other, &renamed),
        }
        let inner = own && !matches!(op, Op::Loop { .. });
        op.for_each_block_mut(|block| {
            block.body = rehoisted(&block.body, inner, outer, map, outer_ty);
            block.result = *map.get(&block.result.0).unwrap_or(&block.result);
        });
        out.push(Instruction {
            id: instruction.id,
            ty: instruction.ty,
            op,
        });
    }
    out
}

/// A value of `ty` with every word zero, made in `out`; `None` for a type
/// with no such literal.
fn zero_of(
    ty: Type,
    structs: &[StructDef],
    next: &mut u32,
    out: &mut Vec<Instruction>,
) -> Option<ValueId> {
    use crate::Scalar::{Bool, Double, Float, Int, Long};
    let value = match ty {
        Type::Scalar(Float) => Value::Float(0.0),
        Type::Scalar(Int) => Value::Int(0),
        Type::Scalar(Bool) => Value::Bool(false),
        Type::Scalar(Double) => Value::Double(0.0),
        Type::Scalar(Long) => Value::Long(0),
        Type::Vector(Float, 2) => Value::Vec2([0.0; 2]),
        Type::Vector(Float, 3) => Value::Vec3([0.0; 3]),
        Type::Vector(Float, 4) => Value::Vec4([0.0; 4]),
        Type::Vector(Int, 2) => Value::IVec2([0; 2]),
        Type::Vector(Int, 3) => Value::IVec3([0; 3]),
        Type::Vector(Int, 4) => Value::IVec4([0; 4]),
        Type::Vector(Double, 2) => Value::DVec2([0.0; 2]),
        Type::Vector(Double, 3) => Value::DVec3(Box::new([0.0; 3])),
        Type::Vector(Double, 4) => Value::DVec4(Box::new([0.0; 4])),
        Type::Vector(Long, 2) => Value::LVec2([0; 2]),
        Type::Vector(Long, 3) => Value::LVec3(Box::new([0; 3])),
        Type::Matrix(Float, 2) => Value::Mat2([0.0; 4]),
        Type::Matrix(Float, 3) => Value::Mat3(Box::new([0.0; 9])),
        Type::Matrix(Float, 4) => Value::Mat4(Box::new([0.0; 16])),
        Type::Matrix(Double, 2) => Value::DMat2(Box::new([0.0; 4])),
        Type::Matrix(Double, 3) => Value::DMat3(Box::new([0.0; 9])),
        Type::Matrix(Double, 4) => Value::DMat4(Box::new([0.0; 16])),
        Type::Struct(index) => {
            let def = structs.get(index as usize)?;
            let parts = def
                .fields
                .iter()
                .map(|field| zero_of(field.ty, structs, next, out))
                .collect::<Option<Vec<_>>>()?;
            let id = ValueId(*next);
            *next += 1;
            out.push(Instruction {
                id,
                ty,
                op: Op::Construct(parts),
            });
            return Some(id);
        }
        _ => return None,
    };
    let id = ValueId(*next);
    *next += 1;
    out.push(Instruction {
        id,
        ty,
        op: Op::Const(value),
    });
    Some(id)
}

/// A copy of `body` under fresh ids, recorded in `ids`; where `own`, an
/// `Index` is `position`, and inside a nested loop or builder it is that
/// one's.
fn copied(
    body: &[Instruction],
    position: i32,
    own: bool,
    ids: &mut HashMap<u32, ValueId>,
    next: &mut u32,
) -> Vec<Instruction> {
    let mut copy = Vec::with_capacity(body.len());
    for instruction in body {
        let fresh = ValueId(*next);
        *next += 1;
        let map = |ids: &HashMap<u32, ValueId>, id: ValueId| *ids.get(&id.0).unwrap_or(&id);
        let mut op = match &instruction.op {
            Op::Index if own => Op::Const(Value::Int(position)),
            other => other.clone(),
        };
        match &mut op {
            Op::If { condition, .. } => *condition = map(ids, *condition),
            Op::Match { scrutinee, .. } => *scrutinee = map(ids, *scrutinee),
            Op::Loop { init, bound, .. } => {
                *init = map(ids, *init);
                if let Some(bound) = bound {
                    *bound = map(ids, *bound);
                }
            }
            other => rename(other, &|id| map(ids, id)),
        }
        let inner = own && !matches!(op, Op::Loop { .. } | Op::Each { .. });
        op.for_each_block_mut(|block| {
            block.body = copied(&block.body, position, inner, ids, next);
            block.result = map(ids, block.result);
        });
        ids.insert(instruction.id.0, fresh);
        copy.push(Instruction {
            id: fresh,
            ty: instruction.ty,
            op,
        });
    }
    copy
}

/// `function` with its calls to short functions written out: callee
/// values take fresh ids, `Arg(i)` reads become the call's operands, and
/// the return value takes the call's place.
/// Whether a call to `callee` is written out where it is made: it gives
/// one value and is short, or takes a wide argument and is not long.
fn writes_out(callee: &Function, body_size: usize, structs: &[StructDef]) -> bool {
    if callee.results.len() != 1 {
        return false;
    }
    let widest = callee
        .args
        .iter()
        .map(|ty| crate::words(structs, *ty))
        .max()
        .unwrap_or(0);
    body_size <= INLINE_LIMIT || (widest >= BIG_ARG_WORDS && body_size <= INLINE_BIG_LIMIT)
}

fn count_calls(body: &[Instruction], counts: &mut HashMap<u32, usize>) {
    for instruction in body {
        if let Op::Call(callee, _) = &instruction.op {
            *counts.entry(*callee).or_insert(0) += 1;
        }
        instruction
            .op
            .for_each_block(|block| count_calls(&block.body, counts));
    }
}

fn count_calls_below(body: &[Instruction], caller_idx: usize, counts: &mut [usize]) {
    for instruction in body {
        if let Op::Call(callee, _) = &instruction.op {
            let idx = *callee as usize;
            if idx < caller_idx
                && let Some(slot) = counts.get_mut(idx)
            {
                *slot = slot.saturating_add(1);
            }
        }
        instruction
            .op
            .for_each_block(|block| count_calls_below(&block.body, caller_idx, counts));
    }
}

fn count_calls_vec(body: &[Instruction], counts: &mut [usize]) {
    for instruction in body {
        if let Op::Call(callee, _) = &instruction.op
            && let Some(slot) = counts.get_mut(*callee as usize)
        {
            *slot = slot.saturating_add(1);
        }
        instruction
            .op
            .for_each_block(|block| count_calls_vec(&block.body, counts));
    }
}

fn inline_calls(
    function: Function,
    functions: &[Function],
    inlinable: &[bool],
    sizes: &[usize],
) -> Function {
    if !inlinable.iter().any(|yes| *yes) {
        return function;
    }
    let mut call_counts = HashMap::new();
    count_calls(&function.body, &mut call_counts);
    if !call_counts
        .keys()
        .any(|&callee| inlinable.get(callee as usize).copied().unwrap_or(false))
    {
        return function;
    }
    let mut pass = Inline {
        functions,
        inlinable,
        sizes,
        call_counts: &call_counts,
        grown: size(&function.body),
        alias: HashMap::new(),
        next: highest(&function.body).saturating_add(1),
    };
    let body = pass.block(function.body);
    Function {
        name: function.name,
        args: function.args,
        body,
        results: function
            .results
            .into_iter()
            .map(|id| pass.map(id))
            .collect(),
        bindings: function
            .bindings
            .into_iter()
            .map(|(id, name)| (pass.map(id), name))
            .collect(),
    }
}

/// Writing short functions out where they are called.
struct Inline<'a> {
    functions: &'a [Function],
    inlinable: &'a [bool],
    sizes: &'a [usize],
    call_counts: &'a HashMap<u32, usize>,
    grown: usize,
    /// Values standing for others: a call's value for what the body
    /// returned, an argument read for its operand.
    alias: HashMap<u32, ValueId>,
    /// The next free value id; the numbering is made dense again later.
    next: u32,
}

impl Inline<'_> {
    fn should_inline(&mut self, callee: u32) -> bool {
        let idx = callee as usize;
        if !self.inlinable.get(idx).copied().unwrap_or(false) {
            return false;
        }
        let callee_size = self.sizes.get(idx).copied().unwrap_or(usize::MAX);
        if callee_size <= TINY_INLINE_LIMIT {
            return true;
        }
        let calls = self.call_counts.get(&callee).copied().unwrap_or(1);
        if callee_size > INLINE_LIMIT && calls.saturating_mul(callee_size) > INLINE_BIG_LIMIT {
            return false;
        }
        let next_size = self.grown.saturating_add(callee_size.saturating_sub(1));
        if next_size > INLINE_CALLER_LIMIT {
            return false;
        }
        self.grown = next_size;
        true
    }

    fn map(&self, id: ValueId) -> ValueId {
        match self.alias.get(&id.0) {
            Some(other) if *other != id => self.map(*other),
            _ => id,
        }
    }

    fn fresh(&mut self) -> ValueId {
        let id = ValueId(self.next);
        self.next += 1;
        id
    }

    fn nested(&mut self, block: Block) -> Block {
        let body = self.block(block.body);
        Block {
            body,
            result: self.map(block.result),
        }
    }

    fn block(&mut self, instructions: Vec<Instruction>) -> Vec<Instruction> {
        let mut out = Vec::with_capacity(instructions.len());
        for instruction in instructions {
            if let Op::Call(callee, ref args) = instruction.op
                && self.should_inline(callee)
            {
                let operands: Vec<ValueId> = args.iter().map(|id| self.map(*id)).collect();
                let callee_fn = &self.functions[callee as usize];
                let mut ids: HashMap<u32, ValueId> = HashMap::new();
                self.written(&callee_fn.body, &operands, &mut ids, &mut out);
                let result = Self::renamed(callee_fn.results[0], &ids, &operands, callee_fn);
                self.alias.insert(instruction.id.0, result);
                continue;
            }
            let mut op = instruction.op;
            match &mut op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    *condition = self.map(*condition);
                    let empty = Block {
                        body: Vec::new(),
                        result: ValueId(0),
                    };
                    *then = self.nested(std::mem::replace(then, empty));
                    let empty = Block {
                        body: Vec::new(),
                        result: ValueId(0),
                    };
                    *otherwise = self.nested(std::mem::replace(otherwise, empty));
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    *scrutinee = self.map(*scrutinee);
                    for (_, block) in arms {
                        let empty = Block {
                            body: Vec::new(),
                            result: ValueId(0),
                        };
                        *block = self.nested(std::mem::replace(block, empty));
                    }
                    let empty = Block {
                        body: Vec::new(),
                        result: ValueId(0),
                    };
                    *otherwise = self.nested(std::mem::replace(otherwise, empty));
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
                        let empty = Block {
                            body: Vec::new(),
                            result: ValueId(0),
                        };
                        *until = self.nested(std::mem::replace(until, empty));
                    }
                    let empty = Block {
                        body: Vec::new(),
                        result: ValueId(0),
                    };
                    *body = self.nested(std::mem::replace(body, empty));
                }
                Op::Each { body, .. } => {
                    let empty = Block {
                        body: Vec::new(),
                        result: ValueId(0),
                    };
                    *body = self.nested(std::mem::replace(body, empty));
                }
                other => rename(other, &|id| self.map(id)),
            }
            out.push(Instruction {
                id: instruction.id,
                ty: instruction.ty,
                op,
            });
        }
        out
    }

    /// A callee value as the caller names it: an argument read is its
    /// operand, anything else its fresh id.
    fn renamed(
        id: ValueId,
        ids: &HashMap<u32, ValueId>,
        operands: &[ValueId],
        callee: &Function,
    ) -> ValueId {
        if let Some(fresh) = ids.get(&id.0) {
            return *fresh;
        }
        if let Some(Op::Arg(index)) = find_op(&callee.body, id) {
            return operands[*index as usize];
        }
        id
    }

    /// The callee's body written into `out` with fresh ids.
    fn written(
        &mut self,
        body: &[Instruction],
        operands: &[ValueId],
        ids: &mut HashMap<u32, ValueId>,
        out: &mut Vec<Instruction>,
    ) {
        for instruction in body {
            if let Op::Arg(index) = &instruction.op {
                ids.insert(instruction.id.0, operands[*index as usize]);
                continue;
            }
            let id = self.fresh();
            let mut op = instruction.op.clone();
            let take = |value: ValueId, ids: &HashMap<u32, ValueId>| -> ValueId {
                ids.get(&value.0).copied().unwrap_or(value)
            };
            match &mut op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    *condition = take(*condition, ids);
                    *then = self.written_block(then, operands, ids);
                    *otherwise = self.written_block(otherwise, operands, ids);
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    *scrutinee = take(*scrutinee, ids);
                    for (_, block) in arms.iter_mut() {
                        *block = self.written_block(block, operands, ids);
                    }
                    *otherwise = self.written_block(otherwise, operands, ids);
                }
                Op::Loop {
                    bound,
                    init,
                    until,
                    body,
                    ..
                } => {
                    *bound = bound.map(|value| take(value, ids));
                    *init = take(*init, ids);
                    *until = until
                        .as_ref()
                        .map(|block| self.written_block(block, operands, ids));
                    *body = self.written_block(body, operands, ids);
                }
                Op::Each { body, .. } => *body = self.written_block(body, operands, ids),
                other => rename(other, &|value| take(value, ids)),
            }
            ids.insert(instruction.id.0, id);
            out.push(Instruction {
                id,
                ty: instruction.ty,
                op,
            });
        }
    }

    fn written_block(
        &mut self,
        block: &Block,
        operands: &[ValueId],
        ids: &mut HashMap<u32, ValueId>,
    ) -> Block {
        let mut body = Vec::with_capacity(block.body.len());
        self.written(&block.body, operands, ids, &mut body);
        Block {
            body,
            result: ids.get(&block.result.0).copied().unwrap_or(block.result),
        }
    }
}

/// The operation a body gives an id, nested blocks included.
fn find_op(body: &[Instruction], id: ValueId) -> Option<&Op> {
    for instruction in body {
        if instruction.id == id {
            return Some(&instruction.op);
        }
        if let Some(nested) = instruction
            .op
            .find_map_block(|block| find_op(&block.body, id))
        {
            return Some(nested);
        }
    }
    None
}

pub(crate) struct Ctx<'a> {
    pub(crate) structs: &'a [StructDef],
    pub(crate) writers: &'a [bool],
    pub(crate) memories: &'a [bool],
}

/// Where a part of one input element comes from: the input, the address,
/// the element's type and the path from the whole.
#[derive(Clone)]
struct Read {
    input: u32,
    at: Option<ValueId>,
    element: Type,
    /// The read of the whole element this part came out of.
    whole: ValueId,
    path: Vec<Step>,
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
            self.matched(body, &bound, cap)
        } else {
            body
        };
        let (body, results, bindings, narrowed_branches) =
            crate::specialize::narrow_branch_structs(self.structs, body, results, bindings, &bound);
        let (body, results, bindings, sweep_cap) = if narrowed_branches {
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

    fn has_narrowable_read(&self, body: &[Instruction]) -> bool {
        body.iter().any(|instruction| {
            let own = match &instruction.op {
                Op::At(input, _) | Op::Sample(input) => self.narrowable(*input, instruction.ty),
                _ => false,
            };
            own || instruction
                .op
                .any_block(|block| self.has_narrowable_read(&block.body))
        })
    }

    /// The body reading only the words it uses: a part taken out of a
    /// whole input element becomes a read of that part alone. The whole
    /// read stays while anything wants it; the sweep drops it otherwise.
    /// Memories are left alone, since a `put` would split part from copy.
    /// Returns the body and the whole reads left unused.
    fn narrowed(&self, body: Vec<Instruction>) -> (Vec<Instruction>, HashSet<u32>) {
        let mut reads: HashMap<u32, Read> = HashMap::new();
        let mut narrowed: HashSet<u32> = HashSet::new();
        let body = self.narrow_body(body, &mut reads, &mut narrowed);
        (body, narrowed)
    }

    fn narrow_body(
        &self,
        body: Vec<Instruction>,
        reads: &mut HashMap<u32, Read>,
        narrowed: &mut HashSet<u32>,
    ) -> Vec<Instruction> {
        let mut out: Vec<Instruction> = Vec::with_capacity(body.len());
        for instruction in body {
            // A part of something already known to be part of an element.
            let step = match &instruction.op {
                Op::Extract(source, k) => reads
                    .get(&source.0)
                    .map(|read| (read.clone(), Step::Field(*k))),
                Op::Subscript(array, index) => reads
                    .get(&array.0)
                    .map(|read| (read.clone(), Step::Index(*index))),
                _ => None,
            };
            if let Some((read, step)) = step {
                let mut path = read.path;
                path.push(step);
                // Only a path naming this very value is rewritten.
                let leads = crate::part_layout(self.structs, read.element, &path)
                    .is_some_and(|layout| layout.ty == instruction.ty);
                if leads {
                    narrowed.insert(read.whole.0);
                    reads.insert(
                        instruction.id.0,
                        Read {
                            input: read.input,
                            at: read.at,
                            element: read.element,
                            whole: read.whole,
                            path: path.clone(),
                        },
                    );
                    out.push(Instruction {
                        id: instruction.id,
                        ty: instruction.ty,
                        op: Op::Part {
                            input: read.input,
                            at: read.at,
                            path,
                        },
                    });
                    continue;
                }
            }
            let op = match instruction.op {
                Op::At(input, at) if self.narrowable(input, instruction.ty) => {
                    reads.insert(
                        instruction.id.0,
                        Read {
                            input,
                            at: Some(at),
                            element: instruction.ty,
                            whole: instruction.id,
                            path: Vec::new(),
                        },
                    );
                    Op::At(input, at)
                }
                Op::Sample(input) if self.narrowable(input, instruction.ty) => {
                    reads.insert(
                        instruction.id.0,
                        Read {
                            input,
                            at: None,
                            element: instruction.ty,
                            whole: instruction.id,
                            path: Vec::new(),
                        },
                    );
                    Op::Sample(input)
                }
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => Op::If {
                    condition,
                    then: self.narrow_block(then, reads, narrowed),
                    otherwise: self.narrow_block(otherwise, reads, narrowed),
                },
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => Op::Match {
                    scrutinee,
                    arms: arms
                        .into_iter()
                        .map(|(values, block)| (values, self.narrow_block(block, reads, narrowed)))
                        .collect(),
                    otherwise: self.narrow_block(otherwise, reads, narrowed),
                },
                Op::Loop {
                    count,
                    bound,
                    init,
                    until,
                    body,
                } => Op::Loop {
                    count,
                    bound,
                    init,
                    until: until.map(|block| self.narrow_block(block, reads, narrowed)),
                    body: self.narrow_block(body, reads, narrowed),
                },
                Op::Each { count, body } => Op::Each {
                    count,
                    body: self.narrow_block(body, reads, narrowed),
                },
                other => other,
            };
            out.push(Instruction {
                id: instruction.id,
                ty: instruction.ty,
                op,
            });
        }
        out
    }

    fn narrow_block(
        &self,
        block: Block,
        reads: &mut HashMap<u32, Read>,
        narrowed: &mut HashSet<u32>,
    ) -> Block {
        Block {
            body: self.narrow_body(block.body, reads, narrowed),
            result: block.result,
        }
    }

    /// Whether a read of this input is worth narrowing: a record or array
    /// element outside the memories.
    fn narrowable(&self, input: u32, element: Type) -> bool {
        matches!(element, Type::Struct(_))
            && !self.memories.get(input as usize).copied().unwrap_or(true)
    }

    /// The body with every short-circuit whose other side is free and
    /// cannot fail written as one operation (`a && b` evaluates `b` always).
    fn folded(&self, body: Vec<Instruction>) -> Vec<Instruction> {
        let settled = |block: &Block| match (block.body.len(), block.body.first()) {
            (1, Some(instruction)) if instruction.id == block.result => match instruction.op {
                Op::Const(Value::Bool(value)) => Some(value),
                _ => None,
            },
            _ => None,
        };
        let cheap = |block: &Block| {
            block.body.len() <= 4
                && block.body.iter().all(|instruction| {
                    !matches!(
                        instruction.op,
                        Op::If { .. }
                            | Op::Match { .. }
                            | Op::Loop { .. }
                            | Op::Each { .. }
                            | Op::Call(..)
                    ) && !self.has_effects(&instruction.op)
                        && (self.cse_safe(&instruction.op)
                            || matches!(instruction.op, Op::Carried | Op::Index))
                        && !can_fail(instruction.ty, &instruction.op)
                })
        };
        let mut out: Vec<Instruction> = Vec::with_capacity(body.len());
        for instruction in body {
            let op = match instruction.op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    let then = self.folded_block(then);
                    let otherwise = self.folded_block(otherwise);
                    match (settled(&then), settled(&otherwise)) {
                        (Some(true), None) if cheap(&otherwise) => {
                            let result = otherwise.result;
                            out.extend(otherwise.body);
                            Op::Binary(BinaryOp::Or, condition, result)
                        }
                        (None, Some(false)) if cheap(&then) => {
                            let result = then.result;
                            out.extend(then.body);
                            Op::Binary(BinaryOp::And, condition, result)
                        }
                        _ => Op::If {
                            condition,
                            then,
                            otherwise,
                        },
                    }
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => Op::Match {
                    scrutinee,
                    arms: arms
                        .into_iter()
                        .map(|(values, block)| (values, self.folded_block(block)))
                        .collect(),
                    otherwise: self.folded_block(otherwise),
                },
                Op::Loop {
                    count,
                    bound,
                    init,
                    until,
                    body,
                } => Op::Loop {
                    count,
                    bound,
                    init,
                    until: until.map(|block| self.folded_block(block)),
                    body: self.folded_block(body),
                },
                Op::Each { count, body } => Op::Each {
                    count,
                    body: self.folded_block(body),
                },
                other => other,
            };
            out.push(Instruction {
                id: instruction.id,
                ty: instruction.ty,
                op,
            });
        }
        out
    }

    fn folded_block(&self, block: Block) -> Block {
        Block {
            body: self.folded(block.body),
            result: block.result,
        }
    }

    /// The body with each loop's invariant instructions (all operands from
    /// outside the loop) lifted before it. Only operations that cannot fail
    /// move, so a failing run reports the same failure.
    fn hoisted(&self, body: Vec<Instruction>) -> Vec<Instruction> {
        let mut out: Vec<Instruction> = Vec::with_capacity(body.len());
        for instruction in body {
            let op = match instruction.op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => Op::If {
                    condition,
                    then: self.hoisted_block(then),
                    otherwise: self.hoisted_block(otherwise),
                },
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => Op::Match {
                    scrutinee,
                    arms: arms
                        .into_iter()
                        .map(|(values, block)| (values, self.hoisted_block(block)))
                        .collect(),
                    otherwise: self.hoisted_block(otherwise),
                },
                Op::Loop {
                    count,
                    bound,
                    init,
                    until,
                    body,
                } => {
                    // Innermost first, so lifted work can leave outer loops.
                    let inner = self.hoisted_block(body);
                    let mut kept = Vec::with_capacity(inner.body.len());
                    // The loop's values are inside it until lifted out.
                    let mut within: HashSet<u32> = defined(&inner.body);
                    if let Some(until) = &until {
                        within.extend(defined(&until.body));
                    }
                    for instruction in inner.body {
                        let liftable = !self.has_effects(&instruction.op)
                            && self.cse_safe(&instruction.op)
                            && !can_fail(instruction.ty, &instruction.op)
                            && !matches!(
                                instruction.op,
                                Op::If { .. }
                                    | Op::Match { .. }
                                    | Op::Loop { .. }
                                    | Op::Each { .. }
                                    | Op::Call(..)
                            )
                            && !instruction
                                .op
                                .any_operand(|operand| within.contains(&operand.0));
                        if liftable {
                            within.remove(&instruction.id.0);
                            out.push(instruction);
                        } else {
                            kept.push(instruction);
                        }
                    }
                    Op::Loop {
                        count,
                        bound,
                        init,
                        until: until.map(|block| self.hoisted_block(block)),
                        body: Block {
                            body: kept,
                            result: inner.result,
                        },
                    }
                }
                Op::Each { count, body } => {
                    // As a loop's: what is the same for every element is
                    // made once, before it.
                    let inner = self.hoisted_block(body);
                    let mut kept = Vec::with_capacity(inner.body.len());
                    let mut within: HashSet<u32> = defined(&inner.body);
                    for instruction in inner.body {
                        let liftable = !self.has_effects(&instruction.op)
                            && self.cse_safe(&instruction.op)
                            && !can_fail(instruction.ty, &instruction.op)
                            && !matches!(
                                instruction.op,
                                Op::If { .. }
                                    | Op::Match { .. }
                                    | Op::Loop { .. }
                                    | Op::Each { .. }
                                    | Op::Call(..)
                            )
                            && !instruction
                                .op
                                .any_operand(|operand| within.contains(&operand.0));
                        if liftable {
                            within.remove(&instruction.id.0);
                            out.push(instruction);
                        } else {
                            kept.push(instruction);
                        }
                    }
                    Op::Each {
                        count,
                        body: Block {
                            body: kept,
                            result: inner.result,
                        },
                    }
                }
                other => other,
            };
            out.push(Instruction {
                id: instruction.id,
                ty: instruction.ty,
                op,
            });
        }
        out
    }

    fn hoisted_block(&self, block: Block) -> Block {
        Block {
            body: self.hoisted(block.body),
            result: block.result,
        }
    }

    /// Whether an instruction must run for what it does, not for its value.
    fn has_effects(&self, op: &Op) -> bool {
        match op {
            // An exchange is where every lane of a group meets: kept where
            // it is written, never moved into a branch or shared.
            Op::Put(..) | Op::Emit(_) | Op::Spend(_) | Op::Look | Op::Exchange(..) => true,
            Op::Call(callee, _) => self.writers.get(*callee as usize).copied().unwrap_or(false),
            other => other.any_block(|block| self.block_has_effects(block)),
        }
    }

    fn block_has_effects(&self, block: &Block) -> bool {
        block.body.iter().any(|i| self.has_effects(&i.op))
    }

    /// Whether two instances of an operation on the same operands give the
    /// same value: pure operations outside blocks, loop state and memories.
    fn cse_safe(&self, op: &Op) -> bool {
        match op {
            Op::Put(..)
            | Op::Emit(_)
            | Op::Spend(_)
            | Op::Look
            | Op::Carried
            | Op::Index
            | Op::Exchange(..) => false,
            Op::If { .. }
            | Op::Match { .. }
            | Op::Loop { .. }
            | Op::Each { .. }
            | Op::Lanes { .. } => false,
            Op::Call(callee, _) => !self.writers.get(*callee as usize).copied().unwrap_or(false),
            Op::Sample(input)
            | Op::At(input, _)
            | Op::AtLinear(input, _)
            | Op::AtFiltered { input, .. }
            | Op::Part { input, .. } => {
                !self.memories.get(*input as usize).copied().unwrap_or(true)
            }
            _ => true,
        }
    }

    /// Drops unneeded instructions of a block, marking what the kept ones
    /// need; visited last to first, so a use precedes its definition.
    fn sweep(&self, body: Vec<Instruction>, used: &mut IdSet) -> Vec<Instruction> {
        let mut kept: Vec<Instruction> = Vec::with_capacity(body.len());
        for instruction in body.into_iter().rev() {
            if !used.contains(instruction.id.0) && !self.has_effects(&instruction.op) {
                continue;
            }
            let op = match instruction.op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    used.insert(condition.0);
                    Op::If {
                        condition,
                        then: self.sweep_block(then, used),
                        otherwise: self.sweep_block(otherwise, used),
                    }
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    used.insert(scrutinee.0);
                    Op::Match {
                        scrutinee,
                        arms: arms
                            .into_iter()
                            .map(|(values, block)| (values, self.sweep_block(block, used)))
                            .collect(),
                        otherwise: self.sweep_block(otherwise, used),
                    }
                }
                Op::Loop {
                    count,
                    bound,
                    init,
                    until,
                    body,
                } => {
                    used.insert(init.0);
                    if let Some(bound) = bound {
                        used.insert(bound.0);
                    }
                    Op::Loop {
                        count,
                        bound,
                        init,
                        until: until.map(|block| self.sweep_block(block, used)),
                        body: self.sweep_block(body, used),
                    }
                }
                Op::Each { count, body } => Op::Each {
                    count,
                    body: self.sweep_block(body, used),
                },
                other => {
                    other.for_each_operand(|operand| used.insert(operand.0));
                    other
                }
            };
            kept.push(Instruction {
                id: instruction.id,
                ty: instruction.ty,
                op,
            });
        }
        kept.reverse();
        kept
    }

    fn sweep_block(&self, block: Block, used: &mut IdSet) -> Block {
        used.insert(block.result.0);
        Block {
            body: self.sweep(block.body, used),
            result: block.result,
        }
    }

    /// Replaces `Op::Part` reads whose parent immutable `Op::At`/`Op::Sample`
    /// or prefix `Op::Part` survived `sweep` in a dominating scope with direct
    /// `Op::Extract` projections from that live value, eliminating redundant
    /// global memory reads without ever reviving dead wide loads.
    fn reuse_live_loads(&self, body: &mut [Instruction]) {
        type LoadKey = (u32, Option<ValueId>, Vec<Step>);
        struct State<'a> {
            structs: &'a [StructDef],
            memories: &'a [bool],
            live: HashMap<LoadKey, (ValueId, Type)>,
            trail: Vec<LoadKey>,
        }
        impl State<'_> {
            fn is_immutable(&self, input: u32) -> bool {
                !self.memories.get(input as usize).copied().unwrap_or(true)
            }

            fn record(&mut self, key: LoadKey, val: (ValueId, Type)) {
                if !self.live.contains_key(&key) {
                    self.live.insert(key.clone(), val);
                    self.trail.push(key);
                }
            }

            fn walk(&mut self, body: &mut [Instruction]) {
                let mark = self.trail.len();
                for instruction in body.iter_mut() {
                    match &instruction.op {
                        Op::At(input, at) if self.is_immutable(*input) => {
                            self.record(
                                (*input, Some(*at), Vec::new()),
                                (instruction.id, instruction.ty),
                            );
                        }
                        Op::Sample(input) if self.is_immutable(*input) => {
                            self.record(
                                (*input, None, Vec::new()),
                                (instruction.id, instruction.ty),
                            );
                        }
                        Op::Part { input, at, path } if self.is_immutable(*input) => {
                            let input = *input;
                            let at = *at;
                            let mut replaced = None;
                            if crate::words(self.structs, instruction.ty) < BIG_ARG_WORDS
                                && let Some((Step::Field(k), prefix)) = path.split_last()
                            {
                                let parent_key = (input, at, prefix.to_vec());
                                if let Some(&(parent_id, parent_ty)) = self.live.get(&parent_key)
                                    && extract_field_ty(self.structs, parent_ty, *k)
                                        == Some(instruction.ty)
                                {
                                    replaced = Some(Op::Extract(parent_id, *k));
                                }
                            }
                            let key = (input, at, path.clone());
                            if let Some(op) = replaced {
                                instruction.op = op;
                            }
                            self.record(key, (instruction.id, instruction.ty));
                        }
                        _ => {}
                    }
                    instruction
                        .op
                        .for_each_block_mut(|block| self.walk(&mut block.body));
                }
                for key in self.trail.drain(mark..) {
                    self.live.remove(&key);
                }
            }
        }
        let mut state = State {
            structs: self.structs,
            memories: self.memories,
            live: HashMap::new(),
            trail: Vec::new(),
        };
        state.walk(body);
    }

    /// Chains of `if`s testing one `Int` value against literals or short
    /// closed ranges, collapsed into one `match` so wide results cross one
    /// join instead of one per branch.
    fn matched(
        &self,
        body: Vec<Instruction>,
        bound: &HashSet<u32>,
        cap: usize,
    ) -> Vec<Instruction> {
        let mut defs = IdDefs::new(cap);
        self.matched_body(body, bound, &mut defs)
    }

    fn matched_body(
        &self,
        body: Vec<Instruction>,
        bound: &HashSet<u32>,
        defs: &mut IdDefs,
    ) -> Vec<Instruction> {
        let mut out = Vec::with_capacity(body.len());
        for instruction in body {
            let Instruction { id, ty, op } = instruction;
            let op = match op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    let then = self.matched_block(then, bound, defs);
                    let otherwise = self.matched_block(otherwise, bound, defs);
                    self.collapse_if(condition, then, otherwise, bound, defs, &mut out)
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => Op::Match {
                    scrutinee,
                    arms: arms
                        .into_iter()
                        .map(|(values, block)| (values, self.matched_block(block, bound, defs)))
                        .collect(),
                    otherwise: self.matched_block(otherwise, bound, defs),
                },
                Op::Loop {
                    count,
                    bound: limit,
                    init,
                    until,
                    body,
                } => Op::Loop {
                    count,
                    bound: limit,
                    init,
                    until: until.map(|block| self.matched_block(block, bound, defs)),
                    body: self.matched_block(body, bound, defs),
                },
                Op::Each { count, body } => Op::Each {
                    count,
                    body: self.matched_block(body, bound, defs),
                },
                Op::Lanes { body } => Op::Lanes {
                    body: self.matched_block(body, bound, defs),
                },
                other => other,
            };
            defs.insert(id.0, (ty, cond_op(ty, &op)));
            out.push(Instruction { id, ty, op });
        }
        out
    }

    fn matched_block(&self, block: Block, bound: &HashSet<u32>, defs: &mut IdDefs) -> Block {
        Block {
            body: self.matched_body(block.body, bound, defs),
            result: block.result,
        }
    }

    fn collapse_if(
        &self,
        condition: ValueId,
        then: Block,
        otherwise: Block,
        bound: &HashSet<u32>,
        defs: &IdDefs,
        out: &mut Vec<Instruction>,
    ) -> Op {
        let Some((scrutinee, first_vals)) = match_set(condition, defs) else {
            return Op::If {
                condition,
                then,
                otherwise,
            };
        };
        let Some((tail, prefix)) = otherwise.body.split_last() else {
            return Op::If {
                condition,
                then,
                otherwise,
            };
        };
        if tail.id != otherwise.result
            || bound.contains(&tail.id.0)
            || prefix.len() > 256
            || !prefix.iter().all(is_condition_prep)
        {
            return Op::If {
                condition,
                then,
                otherwise,
            };
        }
        let matches_next = match &tail.op {
            Op::If {
                condition: next, ..
            } => match_set(*next, defs).is_some_and(|(s, _)| s == scrutinee),
            Op::Match { scrutinee: s, .. } => *s == scrutinee,
            _ => false,
        };
        if !matches_next {
            return Op::If {
                condition,
                then,
                otherwise,
            };
        }
        let mut seen: BTreeSet<i32> = first_vals.iter().copied().collect();
        let more_arms = match &tail.op {
            Op::If {
                condition: next, ..
            } => {
                let (_, vals) = match_set(*next, defs).expect("checked above");
                usize::from(vals.into_iter().any(|v| seen.insert(v)))
            }
            Op::Match { arms, .. } => arms
                .iter()
                .filter(|(vals, _)| vals.iter().copied().any(|v| seen.insert(v)))
                .count(),
            _ => 0,
        };
        if 1 + more_arms < 2 {
            return Op::If {
                condition,
                then,
                otherwise,
            };
        }
        let mut body = otherwise.body;
        let tail = body.pop().expect("non-empty body");
        out.extend(body);
        let mut seen = BTreeSet::new();
        let mut arms = Vec::with_capacity(1 + more_arms);
        let mut push_arm = |values: Vec<i32>, block: Block| {
            let unique: Vec<i32> = values.into_iter().filter(|v| seen.insert(*v)).collect();
            if !unique.is_empty() {
                arms.push((unique, block));
            }
        };
        push_arm(first_vals, then);
        let default = match tail.op {
            Op::If {
                condition: next,
                then: next_then,
                otherwise: next_otherwise,
            } => {
                let (_, next_vals) = match_set(next, defs).expect("checked above");
                push_arm(next_vals, next_then);
                next_otherwise
            }
            Op::Match {
                arms: next_arms,
                otherwise: next_otherwise,
                ..
            } => {
                for (vals, block) in next_arms {
                    push_arm(vals, block);
                }
                next_otherwise
            }
            _ => unreachable!(),
        };
        Op::Match {
            scrutinee,
            arms,
            otherwise: default,
        }
    }
}

/// Scalar operations a later `if`-to-`match` check inspects.
fn cond_op(ty: Type, op: &Op) -> Option<Op> {
    match op {
        Op::Const(Value::Int(_)) => Some(op.clone()),
        Op::Binary(..) if ty == Type::Bool => Some(op.clone()),
        _ => None,
    }
}

/// Pure, infallible condition-building instructions that may move out of an
/// `else` block before the enclosing `match`.
fn is_condition_prep(instruction: &Instruction) -> bool {
    match &instruction.op {
        Op::Const(Value::Int(_) | Value::Bool(_)) | Op::Extract(..) | Op::Subscript(..) => true,
        Op::Unary(UnaryOp::Not, _) => instruction.ty == Type::Bool,
        Op::Binary(
            BinaryOp::Equal
            | BinaryOp::NotEqual
            | BinaryOp::Less
            | BinaryOp::LessEqual
            | BinaryOp::Greater
            | BinaryOp::GreaterEqual
            | BinaryOp::And
            | BinaryOp::Or,
            _,
            _,
        ) => instruction.ty == Type::Bool,
        _ => false,
    }
}

/// `(scrutinee, values)` when `condition` tests one `Int` value against a
/// non-empty set of `i32` selectors above `i32::MIN`.
fn match_set(condition: ValueId, defs: &IdDefs) -> Option<(ValueId, Vec<i32>)> {
    let is_int = |id: ValueId| defs.get(id.0).is_some_and(|(ty, _)| *ty == Type::Int);
    let int_const = |id: ValueId| match defs.get(id.0) {
        Some((_, Some(Op::Const(Value::Int(c))))) => Some(*c),
        _ => None,
    };
    let (_, Some(Op::Binary(op, a, b))) = defs.get(condition.0)? else {
        return None;
    };
    match op {
        BinaryOp::Equal => match (is_int(*a), int_const(*a), is_int(*b), int_const(*b)) {
            (true, None, _, Some(c)) if c != i32::MIN => Some((*a, vec![c])),
            (_, Some(c), true, None) if c != i32::MIN => Some((*b, vec![c])),
            _ => None,
        },
        BinaryOp::Or => {
            let (s1, mut v1) = match_set(*a, defs)?;
            let (s2, v2) = match_set(*b, defs)?;
            if s1 != s2 || v1.len() + v2.len() > 64 {
                return None;
            }
            v1.extend(v2);
            Some((s1, v1))
        }
        BinaryOp::And => {
            let (s1, lower1, bound1) = int_bound(*a, defs)?;
            let (s2, lower2, bound2) = int_bound(*b, defs)?;
            if s1 != s2 || lower1 == lower2 {
                return None;
            }
            let (lo, hi) = if lower1 {
                (bound1, bound2)
            } else {
                (bound2, bound1)
            };
            if lo == i32::MIN || lo > hi || i64::from(hi) - i64::from(lo) > 16 {
                return None;
            }
            Some((s1, (lo..=hi).collect()))
        }
        _ => None,
    }
}

/// `(scrutinee, is_lower, inclusive_bound)` for a one-sided `Int` comparison
/// against a literal.
fn int_bound(condition: ValueId, defs: &IdDefs) -> Option<(ValueId, bool, i32)> {
    let is_int = |id: ValueId| defs.get(id.0).is_some_and(|(ty, _)| *ty == Type::Int);
    let int_const = |id: ValueId| match defs.get(id.0) {
        Some((_, Some(Op::Const(Value::Int(c))))) => Some(*c),
        _ => None,
    };
    let (_, Some(Op::Binary(op, a, b))) = defs.get(condition.0)? else {
        return None;
    };
    if is_int(*a)
        && int_const(*a).is_none()
        && let Some(c) = int_const(*b)
    {
        return match op {
            BinaryOp::GreaterEqual => Some((*a, true, c)),
            BinaryOp::Greater => c.checked_add(1).map(|lo| (*a, true, lo)),
            BinaryOp::LessEqual => Some((*a, false, c)),
            BinaryOp::Less => c.checked_sub(1).map(|hi| (*a, false, hi)),
            _ => None,
        };
    }
    if is_int(*b)
        && int_const(*b).is_none()
        && let Some(c) = int_const(*a)
    {
        return match op {
            BinaryOp::LessEqual => Some((*b, true, c)),
            BinaryOp::Less => c.checked_add(1).map(|lo| (*b, true, lo)),
            BinaryOp::GreaterEqual => Some((*b, false, c)),
            BinaryOp::Greater => c.checked_sub(1).map(|hi| (*b, false, hi)),
            _ => None,
        };
    }
    None
}

/// Every value id a body defines, nested blocks counted.
fn defined(body: &[Instruction]) -> HashSet<u32> {
    let mut ids = HashSet::new();
    fn walk(body: &[Instruction], ids: &mut HashSet<u32>) {
        for instruction in body {
            ids.insert(instruction.id.0);
            instruction
                .op
                .for_each_block(|block| walk(&block.body, ids));
        }
    }
    walk(body, &mut ids);
    ids
}

/// How many operations one compile may run while folding a function's
/// loops.
const LOOP_BUDGET: u32 = 20_000;

/// Result type of `Op::Extract(source, k)` for a struct, matrix, or vector.
fn extract_field_ty(structs: &[StructDef], source: Type, k: u32) -> Option<Type> {
    if let Type::Struct(index) = source {
        structs
            .get(index as usize)?
            .fields
            .get(k as usize)
            .map(|f| f.ty)
    } else if let (Some(order), Some(column)) = (source.order(), source.column()) {
        (k < u32::from(order)).then_some(column)
    } else {
        let (count, lane) = source.lanes()?;
        (k < u32::from(count)).then_some(lane)
    }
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

/// Hard ceiling on inline dense-table length so optimizer scratch memory stays
/// strictly proportional to instruction count and bounded even for huge bodies.
const MAX_DENSE_IDS: usize = 1 << 16;

/// Bounded dense-table capacity sized strictly from instruction count, never
/// from raw [`ValueId`] magnitudes (callers such as `--round-apart` allocate
/// temporary IDs downward from `u32::MAX` before calling [`renumbered`]).
#[inline]
fn dense_cap(body: &[Instruction]) -> usize {
    let n = size(body);
    if n == 0 {
        return 0;
    }
    n.saturating_add(n >> 2)
        .saturating_add(16)
        .min(MAX_DENSE_IDS)
}

/// Hybrid `u32 -> u32` map: O(1) slice for dense IDs `0..dense.len()`, zero-cost
/// `HashMap` fallback for sparse/high IDs (`key >= dense.len()`) or sentinel
/// values (`u32::MAX`). Never resizes `dense` on arbitrary keys.
struct IdMap {
    dense: Vec<u32>,
    sparse: HashMap<u32, u32>,
}

impl IdMap {
    fn new(dense_cap: usize) -> Self {
        Self {
            dense: vec![u32::MAX; dense_cap.min(MAX_DENSE_IDS)],
            sparse: HashMap::new(),
        }
    }

    #[inline]
    fn get(&self, key: u32) -> Option<u32> {
        if let Some(&v) = self.dense.get(key as usize) {
            if v != u32::MAX {
                return Some(v);
            }
            if self.sparse.is_empty() {
                return None;
            }
        }
        self.sparse.get(&key).copied()
    }

    #[inline]
    fn insert(&mut self, key: u32, value: u32) {
        if let Some(slot) = self.dense.get_mut(key as usize) {
            if value != u32::MAX {
                *slot = value;
                if !self.sparse.is_empty() {
                    self.sparse.remove(&key);
                }
            } else {
                *slot = u32::MAX;
                self.sparse.insert(key, value);
            }
        } else {
            self.sparse.insert(key, value);
        }
    }

    fn into_btree_map(self) -> BTreeMap<u32, u32> {
        let mut map: BTreeMap<u32, u32> = self
            .dense
            .into_iter()
            .enumerate()
            .filter_map(|(old, new)| (new != u32::MAX).then_some((old as u32, new)))
            .collect();
        map.extend(self.sparse);
        map
    }
}

/// Hybrid `u32` membership set: O(1) slice for dense IDs `0..dense.len()`,
/// `HashSet` fallback for sparse/high IDs. Never resizes `dense`.
struct IdSet {
    dense: Vec<bool>,
    sparse: HashSet<u32>,
}

impl IdSet {
    fn new(dense_cap: usize) -> Self {
        Self {
            dense: vec![false; dense_cap.min(MAX_DENSE_IDS)],
            sparse: HashSet::new(),
        }
    }

    #[inline]
    fn contains(&self, key: u32) -> bool {
        if let Some(&present) = self.dense.get(key as usize) {
            present
        } else {
            self.sparse.contains(&key)
        }
    }

    #[inline]
    fn insert(&mut self, key: u32) {
        if let Some(slot) = self.dense.get_mut(key as usize) {
            *slot = true;
        } else {
            self.sparse.insert(key);
        }
    }
}

/// Hybrid `u32 -> (Type, Option<Op>)` definition table: O(1) slice for dense
/// IDs `0..dense.len()`, `HashMap` fallback for sparse/high IDs. Never resizes
/// `dense`.
struct IdDefs {
    dense: Vec<Option<(Type, Option<Op>)>>,
    sparse: HashMap<u32, (Type, Option<Op>)>,
}

impl IdDefs {
    fn new(dense_cap: usize) -> Self {
        Self {
            dense: vec![None; dense_cap.min(MAX_DENSE_IDS)],
            sparse: HashMap::new(),
        }
    }

    #[inline]
    fn get(&self, key: u32) -> Option<&(Type, Option<Op>)> {
        if let Some(slot) = self.dense.get(key as usize) {
            slot.as_ref()
        } else {
            self.sparse.get(&key)
        }
    }

    #[inline]
    fn insert(&mut self, key: u32, value: (Type, Option<Op>)) {
        if let Some(slot) = self.dense.get_mut(key as usize) {
            *slot = Some(value);
        } else {
            self.sparse.insert(key, value);
        }
    }
}

#[inline]
fn f32_bits(v: f32) -> u32 {
    if v.is_nan() {
        f32::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
fn f64_bits(v: f64) -> u64 {
    if v.is_nan() {
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

/// Inline-first operand list avoiding heap allocation for 0..=4 operands.
#[derive(Clone, PartialEq, Eq, Hash)]
enum InlineIds {
    Len0,
    Len1(ValueId),
    Len2(ValueId, ValueId),
    Len3([ValueId; 3]),
    Len4([ValueId; 4]),
    Many(Vec<ValueId>),
}

impl InlineIds {
    #[inline]
    fn of(ids: &[ValueId]) -> Self {
        match ids {
            [] => Self::Len0,
            [a] => Self::Len1(*a),
            [a, b] => Self::Len2(*a, *b),
            [a, b, c] => Self::Len3([*a, *b, *c]),
            [a, b, c, d] => Self::Len4([*a, *b, *c, *d]),
            other => Self::Many(other.to_vec()),
        }
    }
}

/// Exact structural key for [`Value`] literals without `Debug` formatting on
/// scalars and vectors.
#[derive(Clone, PartialEq, Eq, Hash)]
enum ConstKey {
    Float(u32),
    Int(i32),
    Bool(bool),
    Vec2([u32; 2]),
    Vec3([u32; 3]),
    Vec4([u32; 4]),
    IVec2([i32; 2]),
    IVec3([i32; 3]),
    IVec4([i32; 4]),
    Double(u64),
    Long(i64),
    Other(String),
}

impl ConstKey {
    #[inline]
    fn of(value: &Value) -> Self {
        match value {
            Value::Float(v) => Self::Float(f32_bits(*v)),
            Value::Int(v) => Self::Int(*v),
            Value::Bool(v) => Self::Bool(*v),
            Value::Vec2(v) => Self::Vec2([f32_bits(v[0]), f32_bits(v[1])]),
            Value::Vec3(v) => Self::Vec3([f32_bits(v[0]), f32_bits(v[1]), f32_bits(v[2])]),
            Value::Vec4(v) => Self::Vec4([
                f32_bits(v[0]),
                f32_bits(v[1]),
                f32_bits(v[2]),
                f32_bits(v[3]),
            ]),
            Value::IVec2(v) => Self::IVec2(*v),
            Value::IVec3(v) => Self::IVec3(*v),
            Value::IVec4(v) => Self::IVec4(*v),
            Value::Double(v) => Self::Double(f64_bits(*v)),
            Value::Long(v) => Self::Long(*v),
            other => Self::Other(format!("{other:?}")),
        }
    }
}

/// Typed CSE key for pure operations, replacing `format!("{ty}|{op:?}")`.
#[derive(Clone, PartialEq, Eq, Hash)]
struct CseKey(Type, CseOp);

#[derive(Clone, PartialEq, Eq, Hash)]
enum CseOp {
    Const(ConstKey),
    Param(u32),
    Arg(u32),
    Unary(UnaryOp, ValueId),
    Binary(BinaryOp, ValueId, ValueId),
    Construct(InlineIds),
    Extract(ValueId, u32),
    Subscript(ValueId, ValueId),
    Call(u32, InlineIds),
    Intrinsic(Intrinsic, InlineIds),
    Nullary(u8),
    Context1(u8, ValueId),
    Input0(u8, u32),
    Input1(u8, u32, ValueId),
    AtFiltered {
        input: u32,
        at: ValueId,
        repeat: bool,
        lod: Option<ValueId>,
        grad: Option<(ValueId, ValueId)>,
    },
    Part(u32, Option<ValueId>, Vec<Step>),
    Meet(Option<ValueId>),
    /// Loop-carried value scoped to its enclosing `Op::Loop` depth (`0` for `Scan` entry).
    Carried(u32),
    /// Loop/builder iteration index scoped to its enclosing `Op::Loop` or `Op::Each` depth.
    Index(u32),
}

impl CseOp {
    #[inline]
    fn of(op: &Op, loop_depth: u32, index_depth: u32) -> Option<Self> {
        Some(match op {
            Op::Const(v) => Self::Const(ConstKey::of(v)),
            Op::Param(i) => Self::Param(*i),
            Op::Arg(i) => Self::Arg(*i),
            Op::Unary(u, a) => Self::Unary(*u, *a),
            Op::Binary(b, a, c) => Self::Binary(*b, *a, *c),
            Op::Construct(parts) => Self::Construct(InlineIds::of(parts)),
            Op::Extract(s, k) => Self::Extract(*s, *k),
            Op::Subscript(a, i) => Self::Subscript(*a, *i),
            Op::Call(f, args) => Self::Call(*f, InlineIds::of(args)),
            Op::Intrinsic(i, args) => Self::Intrinsic(*i, InlineIds::of(args)),
            Op::Coord => Self::Nullary(0),
            Op::Domain => Self::Nullary(1),
            Op::Time => Self::Nullary(2),
            Op::Clock => Self::Nullary(3),
            Op::Rate => Self::Nullary(4),
            Op::Queued => Self::Nullary(5),
            Op::Pointer => Self::Nullary(6),
            Op::PointerDown => Self::Nullary(7),
            Op::Wheel => Self::Nullary(8),
            Op::Pads => Self::Nullary(9),
            Op::Window => Self::Nullary(10),
            Op::Scale => Self::Nullary(11),
            Op::Element => Self::Nullary(12),
            Op::Lane => Self::Nullary(13),
            Op::Button(a) => Self::Context1(0, *a),
            Op::Stick(a) => Self::Context1(1, *a),
            Op::Key(a) => Self::Context1(2, *a),
            Op::Typed(a) => Self::Context1(3, *a),
            Op::Sample(i) => Self::Input0(0, *i),
            Op::Count(i) => Self::Input0(1, *i),
            Op::Size(i) => Self::Input0(2, *i),
            Op::At(i, a) => Self::Input1(0, *i, *a),
            Op::AtLinear(i, a) => Self::Input1(1, *i, *a),
            Op::AtFiltered {
                input,
                at,
                repeat,
                lod,
                grad,
            } => Self::AtFiltered {
                input: *input,
                at: *at,
                repeat: *repeat,
                lod: *lod,
                grad: *grad,
            },
            Op::Part { input, at, path } => Self::Part(*input, *at, path.clone()),
            Op::Meet(given) => Self::Meet(*given),
            Op::Carried => Self::Carried(loop_depth),
            Op::Index => Self::Index(index_depth),
            Op::If { .. }
            | Op::Match { .. }
            | Op::Loop { .. }
            | Op::Each { .. }
            | Op::Lanes { .. }
            | Op::Exchange(..)
            | Op::Put(..)
            | Op::Emit(_)
            | Op::Spend(_)
            | Op::Look => return None,
        })
    }
}

/// The first pass: operands renamed through the aliases so far, parts
/// taken straight from constructions, literals folded, repeats shared.
struct Simplify<'a> {
    ctx: &'a Ctx<'a>,
    /// A value that is another value, by id.
    alias: IdMap,
    /// What each kept value is, for the rewrites that look at it.
    /// Each value's type, and its operation when a rewrite reads it (a
    /// literal, a construction, an extraction); a nested block's
    /// operation is not copied.
    defs: IdDefs,
    /// Flat CSE table across all enclosing blocks, paired with `cse_trail` for
    /// O(1) lookup regardless of nesting depth and exact scope rollback.
    cse: HashMap<CseKey, u32>,
    cse_trail: Vec<CseKey>,
    /// Current `Op::Loop` nesting depth for loop-scoped `Op::Carried` CSE.
    loop_depth: u32,
    /// Current `Op::Loop` / `Op::Each` nesting depth for loop-scoped `Op::Index` CSE.
    index_depth: u32,
}

impl<'a> Simplify<'a> {
    fn new(ctx: &'a Ctx<'a>, cap: usize) -> Self {
        Self {
            ctx,
            alias: IdMap::new(cap),
            defs: IdDefs::new(cap),
            cse: HashMap::new(),
            cse_trail: Vec::new(),
            loop_depth: 0,
            index_depth: 0,
        }
    }

    #[inline]
    fn map(&self, id: ValueId) -> ValueId {
        ValueId(self.alias.get(id.0).unwrap_or(id.0))
    }

    #[inline]
    fn cse_in_scope(&self, op: &Op) -> bool {
        self.ctx.cse_safe(op) || matches!(op, Op::Carried | Op::Index)
    }

    fn register_cse(&mut self, instructions: &[Instruction]) {
        for instruction in instructions {
            if self.cse_in_scope(&instruction.op)
                && let Some(cse_op) = CseOp::of(&instruction.op, self.loop_depth, self.index_depth)
            {
                let key = CseKey(instruction.ty, cse_op);
                if !self.cse.contains_key(&key) {
                    self.cse.insert(key.clone(), instruction.id.0);
                    self.cse_trail.push(key);
                }
            }
        }
    }

    /// An `if`, simplified, and written as one `and` or `or` when it is a
    /// short-circuit whose other side is pure and cannot fail: that side
    /// is emitted before it.
    fn folded_if(
        &mut self,
        condition: ValueId,
        then: Block,
        otherwise: Block,
        out: &mut Vec<Instruction>,
    ) -> Result<ValueId, Op> {
        let condition = self.map(condition);
        let then = self.nested(then);
        let otherwise = self.nested(otherwise);
        if then.body.is_empty() && otherwise.body.is_empty() && then.result == otherwise.result {
            return Ok(then.result);
        }
        let settled = |block: &Block| {
            if block.body.is_empty() {
                return match self.defs.get(block.result.0) {
                    Some((_, Some(Op::Const(Value::Bool(value))))) => Some(*value),
                    _ => None,
                };
            }
            match (block.body.len(), block.body.first()) {
                (1, Some(instruction)) if instruction.id == block.result => match instruction.op {
                    Op::Const(Value::Bool(value)) => Some(value),
                    _ => None,
                },
                _ => None,
            }
        };
        let ctx = self.ctx;
        let cheap = |block: &Block| {
            block.body.len() <= 4
                && block.body.iter().all(|instruction| {
                    !matches!(
                        instruction.op,
                        Op::If { .. }
                            | Op::Match { .. }
                            | Op::Loop { .. }
                            | Op::Each { .. }
                            | Op::Call(..)
                    ) && !ctx.has_effects(&instruction.op)
                        && (ctx.cse_safe(&instruction.op)
                            || matches!(instruction.op, Op::Carried | Op::Index))
                        && !can_fail(instruction.ty, &instruction.op)
                })
        };
        match (settled(&then), settled(&otherwise)) {
            (Some(true), Some(false)) => Ok(condition),
            (Some(false), Some(true)) => Err(Op::Unary(UnaryOp::Not, condition)),
            // `a || b`: true where `a` holds, else what `b` says.
            (Some(true), None) if cheap(&otherwise) => {
                let result = otherwise.result;
                self.register_cse(&otherwise.body);
                out.extend(otherwise.body);
                Err(Op::Binary(BinaryOp::Or, condition, result))
            }
            // `a && b`: what `b` says where `a` holds, else false.
            (None, Some(false)) if cheap(&then) => {
                let result = then.result;
                self.register_cse(&then.body);
                out.extend(then.body);
                Err(Op::Binary(BinaryOp::And, condition, result))
            }
            _ => Err(Op::If {
                condition,
                then,
                otherwise,
            }),
        }
    }

    fn block(&mut self, instructions: Vec<Instruction>) -> Vec<Instruction> {
        let scope_mark = self.cse_trail.len();
        let mut out = Vec::with_capacity(instructions.len());
        for instruction in instructions {
            let id = instruction.id;
            let ty = instruction.ty;
            // A branch on a literal is the block it takes, which joins
            // this one: only that block would have run.
            let op = match self.taken(instruction.op) {
                Ok(taken) => {
                    let taken = self.nested(taken);
                    self.register_cse(&taken.body);
                    out.extend(taken.body);
                    self.alias.insert(id.0, taken.result.0);
                    continue;
                }
                Err(op) => op,
            };
            let op = match op {
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => match self.folded_if(condition, then, otherwise, &mut out) {
                    Ok(same) => {
                        self.alias.insert(id.0, same.0);
                        continue;
                    }
                    Err(folded @ Op::If { .. }) => {
                        self.defs.insert(id.0, (ty, read_later(&folded)));
                        out.push(Instruction { id, ty, op: folded });
                        continue;
                    }
                    Err(folded) => folded,
                },
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => Op::Match {
                    scrutinee: self.map(scrutinee),
                    arms: arms
                        .into_iter()
                        .map(|(values, block)| (values, self.nested(block)))
                        .collect(),
                    otherwise: self.nested(otherwise),
                },
                Op::Loop {
                    count,
                    bound,
                    init,
                    until,
                    body,
                } => {
                    let bound = bound.map(|bound| self.map(bound));
                    let init = self.map(init);
                    let prev_loop = self.loop_depth;
                    let prev_index = self.index_depth;
                    self.loop_depth += 1;
                    self.index_depth += 1;
                    let until = until.map(|block| self.nested(block));
                    let body = self.nested(body);
                    self.loop_depth = prev_loop;
                    self.index_depth = prev_index;
                    let loop_op = Op::Loop {
                        count,
                        bound,
                        init,
                        until,
                        body,
                    };
                    // A pure loop over a known count and initial value
                    // runs here, once.
                    match self.run_loop(&loop_op) {
                        Some(value) => Op::Const(value),
                        None => loop_op,
                    }
                }
                Op::Each { count, body } => {
                    let prev_index = self.index_depth;
                    self.index_depth += 1;
                    let body = self.nested(body);
                    self.index_depth = prev_index;
                    Op::Each { count, body }
                }
                mut other => {
                    rename(&mut other, &|v| self.map(v));
                    other
                }
            };
            // A part straight out of its construction is that part.
            if let Op::Extract(source, k) = &op
                && let Some((_, Some(Op::Construct(parts)))) = self.defs.get(source.0)
                && let Some(part) = parts.get(*k as usize)
                && self
                    .defs
                    .get(part.0)
                    .is_some_and(|(part_ty, _)| *part_ty == ty)
            {
                self.alias.insert(id.0, part.0);
                continue;
            }
            // A vector rebuilt from all of its own components is the vector.
            if let Op::Construct(parts) = &op
                && let Some(whole) = self.rebuilt(parts, ty)
            {
                self.alias.insert(id.0, whole);
                continue;
            }
            // Literals fold when the backends' arithmetic gives one value.
            let op = match self.fold(&op, ty) {
                Some(value) => Op::Const(value),
                None => op,
            };
            // A repeat of a pure operation is the first one.
            if self.cse_in_scope(&op)
                && let Some(cse_op) = CseOp::of(&op, self.loop_depth, self.index_depth)
            {
                let key = CseKey(ty, cse_op);
                if let Some(&first) = self.cse.get(&key) {
                    self.alias.insert(id.0, first);
                    continue;
                }
                self.cse.insert(key.clone(), id.0);
                self.cse_trail.push(key);
            }
            self.defs.insert(id.0, (ty, read_later(&op)));
            out.push(Instruction { id, ty, op });
        }
        for key in self.cse_trail.drain(scope_mark..) {
            self.cse.remove(&key);
        }
        out
    }

    /// The block an `if` or a `match` takes when what it tests is a
    /// literal.
    fn taken(&self, op: Op) -> Result<Block, Op> {
        let literal = |id: ValueId| match self.defs.get(self.map(id).0) {
            Some((_, Some(Op::Const(value)))) => Some(value),
            _ => None,
        };
        match op {
            Op::If {
                condition,
                then,
                otherwise,
            } => match literal(condition) {
                Some(Value::Bool(true)) => Ok(then),
                Some(Value::Bool(false)) => Ok(otherwise),
                _ => Err(Op::If {
                    condition,
                    then,
                    otherwise,
                }),
            },
            Op::Match {
                scrutinee,
                mut arms,
                otherwise,
            } => match literal(scrutinee) {
                Some(&Value::Int(value)) => {
                    if let Some(pos) = arms.iter().position(|(values, _)| values.contains(&value)) {
                        Ok(arms.swap_remove(pos).1)
                    } else {
                        Ok(otherwise)
                    }
                }
                _ => Err(Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                }),
            },
            other => Err(other),
        }
    }

    fn nested(&mut self, block: Block) -> Block {
        let body = self.block(block.body);
        Block {
            body,
            result: self.map(block.result),
        }
    }

    /// The vector, matrix, array or struct these parts are all of, in
    /// order, if any.
    fn rebuilt(&self, parts: &[ValueId], ty: Type) -> Option<u32> {
        let (Some(Op::Extract(first, 0)), _) = (&self.defs.get(parts[0].0)?.1, ()) else {
            return None;
        };
        let whole = first.0;
        let (whole_ty, _) = self.defs.get(whole)?;
        if *whole_ty != ty {
            return None;
        }
        let count = match ty {
            Type::Struct(index) => self.ctx.structs[index as usize].fields.len(),
            other => other
                .order()
                .or(other.lanes().map(|(n, _)| n))
                .map(usize::from)?,
        };
        if parts.len() != count {
            return None;
        }
        let all = parts.iter().enumerate().all(|(k, part)| {
            matches!(self.defs.get(part.0), Some((_, Some(Op::Extract(source, at)))) if source.0 == whole && *at as usize == k)
        });
        all.then_some(whole)
    }

    /// A loop with a known count, a literal initial value and a pure,
    /// infallible body without Field reads or calls, run to a literal
    /// within [`LOOP_BUDGET`].
    fn run_loop(&self, op: &Op) -> Option<Value> {
        let Op::Loop {
            count,
            bound: None,
            init,
            until,
            body,
        } = op
        else {
            return None;
        };
        let mut env: HashMap<u32, Value> = HashMap::new();
        let mut carried = self.known(*init, &env)?;
        let mut budget = LOOP_BUDGET;
        for index in 0..*count {
            if let Some(until) = until
                && self.run_block(until, &carried, index, &mut env, &mut budget)?
                    == Value::Bool(true)
            {
                return Some(carried);
            }
            carried = self.run_block(body, &carried, index, &mut env, &mut budget)?;
        }
        Some(carried)
    }

    /// Runs a block of the loop: every instruction in order, then its yield.
    fn run_block(
        &self,
        block: &Block,
        carried: &Value,
        index: u32,
        env: &mut HashMap<u32, Value>,
        budget: &mut u32,
    ) -> Option<Value> {
        for instruction in &block.body {
            *budget = budget.checked_sub(1)?;
            let value = self.run_op(&instruction.op, carried, index, env, budget)?;
            env.insert(instruction.id.0, value);
        }
        self.known(block.result, env)
    }

    /// One operation of the loop being run.
    fn run_op(
        &self,
        op: &Op,
        carried: &Value,
        index: u32,
        env: &mut HashMap<u32, Value>,
        budget: &mut u32,
    ) -> Option<Value> {
        match op {
            Op::Const(value) => Some(value.clone()),
            Op::Carried => Some(carried.clone()),
            Op::Index => Some(Value::Int(index as i32)),
            Op::Unary(unary, a) => fold_unary(*unary, self.known(*a, env)?),
            Op::Binary(binary, a, b) => {
                fold_binary(*binary, self.known(*a, env)?, self.known(*b, env)?)
            }
            Op::Intrinsic(intrinsic, args) => {
                let values: Option<Vec<Value>> =
                    args.iter().map(|arg| self.known(*arg, env)).collect();
                fold_intrinsic(*intrinsic, &values?)
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                let taken = match self.known(*condition, env)? {
                    Value::Bool(true) => then,
                    Value::Bool(false) => otherwise,
                    _ => return None,
                };
                self.run_block(taken, carried, index, env, budget)
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                let Value::Int(value) = self.known(*scrutinee, env)? else {
                    return None;
                };
                let taken = arms
                    .iter()
                    .find(|(values, _)| values.contains(&value))
                    .map(|(_, block)| block)
                    .unwrap_or(otherwise);
                self.run_block(taken, carried, index, env, budget)
            }
            // An inner loop has its own carried value and index.
            Op::Loop {
                count,
                bound: None,
                init,
                until,
                body,
            } => {
                let mut inner = self.known(*init, env)?;
                for step in 0..*count {
                    *budget = budget.checked_sub(1)?;
                    if let Some(until) = until
                        && self.run_block(until, &inner, step, env, budget)? == Value::Bool(true)
                    {
                        return Some(inner);
                    }
                    inner = self.run_block(body, &inner, step, env, budget)?;
                }
                Some(inner)
            }
            _ => None,
        }
    }

    /// A value during the run: computed by it, or a literal from outside.
    fn known(&self, id: ValueId, env: &HashMap<u32, Value>) -> Option<Value> {
        if let Some(value) = env.get(&id.0) {
            return Some(value.clone());
        }
        match self.defs.get(id.0) {
            Some((_, Some(Op::Const(value)))) => Some(value.clone()),
            _ => None,
        }
    }

    /// The literal an operation on literals gives, when it cannot fail.
    fn fold(&self, op: &Op, ty: Type) -> Option<Value> {
        if !matches!(
            ty,
            Type::Float
                | Type::Int
                | Type::Bool
                | Type::Vec2
                | Type::Vec3
                | Type::Vec4
                | Type::IVec2
                | Type::IVec3
                | Type::IVec4
        ) {
            return None;
        }
        let literal = |id: &ValueId| match self.defs.get(id.0) {
            Some((_, Some(Op::Const(value)))) => Some(value.clone()),
            _ => None,
        };
        match op {
            Op::Unary(unary, a) => fold_unary(*unary, literal(a)?),
            Op::Binary(binary, a, b) => fold_binary(*binary, literal(a)?, literal(b)?),
            Op::Intrinsic(intrinsic, args) => {
                let values: Option<Vec<Value>> = args.iter().map(literal).collect();
                fold_intrinsic(*intrinsic, &values?)
            }
            Op::Construct(parts) => match (ty, parts.as_slice()) {
                (Type::Vec2, [a, b]) => match (literal(a)?, literal(b)?) {
                    (Value::Float(x), Value::Float(y)) => Some(Value::Vec2([x, y])),
                    _ => None,
                },
                (Type::Vec3, [a, b, c]) => match (literal(a)?, literal(b)?, literal(c)?) {
                    (Value::Float(x), Value::Float(y), Value::Float(z)) => {
                        Some(Value::Vec3([x, y, z]))
                    }
                    _ => None,
                },
                (Type::Vec4, [a, b, c, d]) => {
                    match (literal(a)?, literal(b)?, literal(c)?, literal(d)?) {
                        (Value::Float(x), Value::Float(y), Value::Float(z), Value::Float(w)) => {
                            Some(Value::Vec4([x, y, z, w]))
                        }
                        _ => None,
                    }
                }
                (Type::IVec2, [a, b]) => match (literal(a)?, literal(b)?) {
                    (Value::Int(x), Value::Int(y)) => Some(Value::IVec2([x, y])),
                    _ => None,
                },
                (Type::IVec3, [a, b, c]) => match (literal(a)?, literal(b)?, literal(c)?) {
                    (Value::Int(x), Value::Int(y), Value::Int(z)) => Some(Value::IVec3([x, y, z])),
                    _ => None,
                },
                (Type::IVec4, [a, b, c, d]) => {
                    match (literal(a)?, literal(b)?, literal(c)?, literal(d)?) {
                        (Value::Int(x), Value::Int(y), Value::Int(z), Value::Int(w)) => {
                            Some(Value::IVec4([x, y, z, w]))
                        }
                        _ => None,
                    }
                }
                _ => None,
            },
            Op::Extract(source, k) => match literal(source)? {
                Value::Vec2(v) => v.get(*k as usize).copied().map(Value::Float),
                Value::Vec3(v) => v.get(*k as usize).copied().map(Value::Float),
                Value::Vec4(v) => v.get(*k as usize).copied().map(Value::Float),
                Value::IVec2(v) => v.get(*k as usize).copied().map(Value::Int),
                Value::IVec3(v) => v.get(*k as usize).copied().map(Value::Int),
                Value::IVec4(v) => v.get(*k as usize).copied().map(Value::Int),
                _ => None,
            },
            _ => None,
        }
    }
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

/// The components of a literal as floats, and back.
fn floats(value: Value) -> Option<Vec<f32>> {
    match value {
        Value::Float(v) => Some(vec![v]),
        Value::Vec2(v) => Some(v.to_vec()),
        Value::Vec3(v) => Some(v.to_vec()),
        Value::Vec4(v) => Some(v.to_vec()),
        _ => None,
    }
}

fn from_floats(parts: &[f32]) -> Option<Value> {
    match parts {
        [x] => Some(Value::Float(*x)),
        [x, y] => Some(Value::Vec2([*x, *y])),
        [x, y, z] => Some(Value::Vec3([*x, *y, *z])),
        [x, y, z, w] => Some(Value::Vec4([*x, *y, *z, *w])),
        _ => None,
    }
}

/// Two float literals componentwise, a `Float` beside a vector broadcast.
fn zip(a: Value, b: Value, f: impl Fn(f32, f32) -> f32) -> Option<Value> {
    let (a, b) = (floats(a)?, floats(b)?);
    let n = a.len().max(b.len());
    if a.len() != 1 && b.len() != 1 && a.len() != b.len() {
        return None;
    }
    let parts: Vec<f32> = (0..n)
        .map(|k| {
            let x = if a.len() == 1 { a[0] } else { a[k] };
            let y = if b.len() == 1 { b[0] } else { b[k] };
            f(x, y)
        })
        .collect();
    from_floats(&parts)
}

fn map(a: Value, f: impl Fn(f32) -> f32) -> Option<Value> {
    let parts: Vec<f32> = floats(a)?.into_iter().map(f).collect();
    from_floats(&parts)
}

fn fold_unary(op: UnaryOp, a: Value) -> Option<Value> {
    match (op, a) {
        (UnaryOp::Neg, Value::Int(v)) => v.checked_neg().map(Value::Int),
        (UnaryOp::Neg, other) => map(other, |v| -v),
        (UnaryOp::Not, Value::Bool(v)) => Some(Value::Bool(!v)),
        _ => None,
    }
}

fn fold_binary(op: BinaryOp, a: Value, b: Value) -> Option<Value> {
    use BinaryOp::*;
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => match op {
            Add => x.checked_add(y).map(Value::Int),
            Sub => x.checked_sub(y).map(Value::Int),
            Mul => x.checked_mul(y).map(Value::Int),
            Div if y != 0 => x.checked_div(y).map(Value::Int),
            Rem if y != 0 => x.checked_rem(y).map(Value::Int),
            Less => Some(Value::Bool(x < y)),
            LessEqual => Some(Value::Bool(x <= y)),
            Greater => Some(Value::Bool(x > y)),
            GreaterEqual => Some(Value::Bool(x >= y)),
            Equal => Some(Value::Bool(x == y)),
            NotEqual => Some(Value::Bool(x != y)),
            BitAnd => Some(Value::Int(x & y)),
            BitOr => Some(Value::Int(x | y)),
            BitXor => Some(Value::Int(x ^ y)),
            // The count modulo 32, as every backend takes it.
            Shl => Some(Value::Int(x.wrapping_shl(y as u32))),
            Shr => Some(Value::Int(x.wrapping_shr(y as u32))),
            Ushr => Some(Value::Int((x as u32).wrapping_shr(y as u32) as i32)),
            _ => None,
        },
        (Value::Bool(x), Value::Bool(y)) => match op {
            And => Some(Value::Bool(x && y)),
            Or => Some(Value::Bool(x || y)),
            Equal => Some(Value::Bool(x == y)),
            NotEqual => Some(Value::Bool(x != y)),
            _ => None,
        },
        (a, b) => match op {
            Add => zip(a, b, |x, y| x + y),
            Sub => zip(a, b, |x, y| x - y),
            Mul => zip(a, b, |x, y| x * y),
            Div => zip(a, b, |x, y| x / y),
            Rem => zip(a, b, |x, y| x % y),
            Less | LessEqual | Greater | GreaterEqual => {
                let (Value::Float(x), Value::Float(y)) = (a, b) else {
                    return None;
                };
                Some(Value::Bool(match op {
                    Less => x < y,
                    LessEqual => x <= y,
                    Greater => x > y,
                    _ => x >= y,
                }))
            }
            Equal | NotEqual => {
                let (x, y) = (floats(a)?, floats(b)?);
                if x.len() != y.len() {
                    return None;
                }
                let same = x.iter().zip(&y).all(|(p, q)| p == q);
                Some(Value::Bool(if op == Equal { same } else { !same }))
            }
            _ => None,
        },
    }
}

fn fold_intrinsic(intrinsic: Intrinsic, args: &[Value]) -> Option<Value> {
    use Intrinsic::*;
    let sign = |v: f32| {
        if v > 0.0 {
            1.0
        } else if v < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    match (intrinsic, args) {
        (Floor, [a]) => map(a.clone(), f32::floor),
        (Ceil, [a]) => map(a.clone(), f32::ceil),
        (Round, [a]) => map(a.clone(), f32::round_ties_even),
        (Trunc, [a]) => map(a.clone(), f32::trunc),
        (Fract, [a]) => map(a.clone(), |v| v - v.floor()),
        (Abs, [Value::Int(v)]) => Some(Value::Int(v.wrapping_abs())),
        (Abs, [a]) => map(a.clone(), f32::abs),
        (Sign, [Value::Int(v)]) => Some(Value::Int(v.signum())),
        (Sign, [a]) => map(a.clone(), sign),
        (Min, [Value::Int(x), Value::Int(y)]) => Some(Value::Int((*x).min(*y))),
        (Max, [Value::Int(x), Value::Int(y)]) => Some(Value::Int((*x).max(*y))),
        (Min, [a, b]) => zip(a.clone(), b.clone(), f32::min),
        (Max, [a, b]) => zip(a.clone(), b.clone(), f32::max),
        (Clamp, [Value::Int(v), Value::Int(low), Value::Int(high)]) => {
            Some(Value::Int((*v).max(*low).min(*high)))
        }
        (Clamp, [v, low, high]) => {
            let floored = zip(v.clone(), low.clone(), f32::max)?;
            zip(floored, high.clone(), f32::min)
        }
        (ToFloat, [Value::Int(v)]) => Some(Value::Float(*v as f32)),
        (ToFloat, [Value::Bool(v)]) => Some(Value::Float(if *v { 1.0 } else { 0.0 })),
        (ToInt, [Value::Float(v)]) => Some(Value::Int(*v as i32)),
        (ToInt, [Value::Bool(v)]) => Some(Value::Int(i32::from(*v))),
        _ => None,
    }
}

/// A function numbered again in pre-order, its operands following, as
/// [`validate`](crate::validate) asks: for a pass that adds instructions or
/// takes them away.
pub fn renumbered(mut function: Function) -> Function {
    let cap = dense_cap(&function.body);
    let mut renumber = Renumber::new(cap);
    renumber.block(&mut function.body);
    for id in &mut function.results {
        *id = renumber.map(*id);
    }
    for (id, _) in &mut function.bindings {
        *id = renumber.map(*id);
    }
    function
}

/// [`renumbered`], and each kept instruction's old id with its new one.
pub(crate) fn renumbered_from(mut function: Function) -> (Function, BTreeMap<u32, u32>) {
    let cap = dense_cap(&function.body);
    let mut renumber = Renumber::new(cap);
    renumber.block(&mut function.body);
    for id in &mut function.results {
        *id = renumber.map(*id);
    }
    for (id, _) in &mut function.bindings {
        *id = renumber.map(*id);
    }
    let map = renumber.ids.into_btree_map();
    (function, map)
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

/// The operation a later rewrite may read: a literal, a construction or an
/// extraction, which hold no block.
fn read_later(op: &Op) -> Option<Op> {
    matches!(op, Op::Const(_) | Op::Construct(_) | Op::Extract(..)).then(|| op.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Capability, Manifest, Mode, Port, PortType};

    #[test]
    fn typed_cse_rolls_back_sibling_branch_scopes_and_preserves_signed_zero() {
        // Outer computes `x = element()`; `then` and `otherwise` each compute
        // `x + 1.0`, which must stay scoped to each branch (rollback on exit),
        // while `-0.0` and `+0.0` remain distinct constants.
        let module = Module {
            manifest: Manifest {
                id: "test.cse@1".parse().unwrap(),
                mode: Mode::Map,
                requires: [Capability::FieldWrite].into_iter().collect(),
                inputs: vec![],
                params: vec![],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        shape: crate::Shape::Rows,
                        schema: crate::schema_of(Type::Vec2, &[]).unwrap(),
                        element: Type::Vec2,
                    },
                }],
                memories: vec![],
                budget: crate::DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "compute".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Int,
                        op: Op::Element,
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Bool,
                        op: Op::Binary(BinaryOp::Greater, ValueId(0), ValueId(1)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(-0.0)),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.0)),
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: Type::Float,
                        op: Op::If {
                            condition: ValueId(2),
                            then: Block {
                                body: vec![Instruction {
                                    id: ValueId(6),
                                    ty: Type::Float,
                                    op: Op::Intrinsic(Intrinsic::ToFloat, vec![ValueId(0)]),
                                }],
                                result: ValueId(6),
                            },
                            otherwise: Block {
                                body: vec![Instruction {
                                    id: ValueId(7),
                                    ty: Type::Float,
                                    op: Op::Intrinsic(Intrinsic::ToFloat, vec![ValueId(0)]),
                                }],
                                result: ValueId(7),
                            },
                        },
                    },
                    Instruction {
                        id: ValueId(8),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Add, ValueId(5), ValueId(3)),
                    },
                    Instruction {
                        id: ValueId(9),
                        ty: Type::Vec2,
                        op: Op::Construct(vec![ValueId(8), ValueId(4)]),
                    },
                ],
                results: vec![ValueId(9)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        };
        let optimized = optimize(module);
        // Validation enforces SSA scoping: if `otherwise` illegally reused
        // `then`'s CSE entry, validation fails immediately.
        let validated = crate::validate(optimized).expect("optimized IR must validate");
        let neg_zero = validated.entry.body.iter().any(
            |i| matches!(i.op, Op::Const(Value::Float(v)) if v == 0.0 && v.is_sign_negative()),
        );
        let pos_zero = validated.entry.body.iter().any(
            |i| matches!(i.op, Op::Const(Value::Float(v)) if v == 0.0 && v.is_sign_positive()),
        );
        assert!(
            neg_zero && pos_zero,
            "signed zeros must not be merged by CSE"
        );
    }

    #[test]
    fn renumbered_handles_sparse_u32_max_ids_like_round_apart() {
        // Mirrors `entelechy-session`'s `--round-apart`, which synthesizes
        // temporary instructions counting down from `u32::MAX` before calling
        // `renumbered`. Dense storage must remain O(instruction_count).
        let func = Function {
            name: "compute".into(),
            args: vec![Type::Float, Type::Float],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Arg(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Arg(1),
                },
                Instruction {
                    id: ValueId(u32::MAX),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(u32::MAX - 1),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Div, ValueId(u32::MAX), ValueId(1)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(u32::MAX - 1)),
                },
            ],
            results: vec![ValueId(2)],
            bindings: vec![(ValueId(u32::MAX - 1), "inv".into())],
        };

        let dense = renumbered(func.clone());
        let ids: Vec<u32> = dense.body.iter().map(|i| i.id.0).collect();
        assert_eq!(ids, vec![0, 1, 2, 3, 4]);
        assert_eq!(
            dense.body[3].op,
            Op::Binary(BinaryOp::Div, ValueId(2), ValueId(1))
        );
        assert_eq!(
            dense.body[4].op,
            Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(3))
        );
        assert_eq!(dense.results, vec![ValueId(4)]);
        assert_eq!(dense.bindings, vec![(ValueId(3), "inv".into())]);

        let (dense_from, map) = renumbered_from(func);
        assert_eq!(dense_from, dense);
        assert_eq!(
            map,
            BTreeMap::from([(0, 0), (1, 1), (2, 4), (u32::MAX - 1, 3), (u32::MAX, 2),])
        );
    }

    #[test]
    fn id_tables_keep_dense_bounded_and_handle_u32_max_sentinel() {
        let mut map = IdMap::new(8);
        assert_eq!(map.dense.len(), 8);
        map.insert(0, u32::MAX);
        map.insert(u32::MAX, 42);
        map.insert(u32::MAX - 1, u32::MAX);
        assert_eq!(map.dense.len(), 8);
        assert_eq!(map.get(0), Some(u32::MAX));
        assert_eq!(map.get(1), None);
        assert_eq!(map.get(u32::MAX), Some(42));
        assert_eq!(map.get(u32::MAX - 1), Some(u32::MAX));
        map.insert(0, 7);
        assert_eq!(map.get(0), Some(7));
        let btree = map.into_btree_map();
        assert_eq!(
            btree,
            BTreeMap::from([(0, 7), (u32::MAX - 1, u32::MAX), (u32::MAX, 42)])
        );

        let mut set = IdSet::new(8);
        set.insert(3);
        set.insert(u32::MAX);
        assert_eq!(set.dense.len(), 8);
        assert!(set.contains(3));
        assert!(!set.contains(4));
        assert!(set.contains(u32::MAX));
        assert!(!set.contains(u32::MAX - 1));

        let mut defs = IdDefs::new(8);
        defs.insert(2, (Type::Int, None));
        defs.insert(u32::MAX, (Type::Float, Some(Op::Const(Value::Float(1.0)))));
        assert_eq!(defs.dense.len(), 8);
        assert_eq!(defs.get(2).map(|(ty, _)| *ty), Some(Type::Int));
        assert!(defs.get(1).is_none());
        assert_eq!(defs.get(u32::MAX).map(|(ty, _)| *ty), Some(Type::Float));
    }

    #[test]
    fn loop_scoped_cse_dedups_carried_and_index_and_folds_short_circuits_and_const_vecs() {
        // Outer loop carries `Vec2`; inner `if` short-circuit uses `Carried`
        // and outer CSE'd `false`; a nested loop has its own `Carried` and
        // `Index` which must never alias the outer loop's; constant `Construct`
        // folds into `Op::Const(Vec2)` while preserving `-0.0`.
        let module = Module {
            manifest: Manifest {
                id: "test.loop_cse@1".parse().unwrap(),
                mode: Mode::Map,
                requires: [Capability::FieldWrite].into_iter().collect(),
                inputs: vec![],
                params: vec![],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        shape: crate::Shape::Rows,
                        schema: crate::schema_of(Type::Vec2, &[]).unwrap(),
                        element: Type::Vec2,
                    },
                }],
                memories: vec![],
                budget: crate::DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "compute".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Int,
                        op: Op::Element,
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(-0.0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(1.0)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Vec2,
                        op: Op::Construct(vec![ValueId(1), ValueId(2)]),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Bool,
                        op: Op::Const(Value::Bool(false)),
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(0)),
                    },
                    Instruction {
                        id: ValueId(6),
                        ty: Type::Bool,
                        op: Op::Binary(BinaryOp::Greater, ValueId(0), ValueId(5)),
                    },
                    Instruction {
                        id: ValueId(7),
                        ty: Type::Vec2,
                        op: Op::Loop {
                            count: 4,
                            bound: Some(ValueId(0)),
                            init: ValueId(3),
                            until: None,
                            body: Block {
                                body: vec![
                                    Instruction {
                                        id: ValueId(8),
                                        ty: Type::Vec2,
                                        op: Op::Carried,
                                    },
                                    Instruction {
                                        id: ValueId(9),
                                        ty: Type::Int,
                                        op: Op::Index,
                                    },
                                    // Second `Carried` and `Index` in same loop must CSE.
                                    Instruction {
                                        id: ValueId(10),
                                        ty: Type::Vec2,
                                        op: Op::Carried,
                                    },
                                    Instruction {
                                        id: ValueId(11),
                                        ty: Type::Int,
                                        op: Op::Index,
                                    },
                                    // Short-circuit `&&` yielding outer `const false` (`%4`)
                                    // with `ToInt` + `Carried` must fold into `BinaryOp::And`.
                                    Instruction {
                                        id: ValueId(12),
                                        ty: Type::Bool,
                                        op: Op::If {
                                            condition: ValueId(6),
                                            then: Block {
                                                body: vec![
                                                    Instruction {
                                                        id: ValueId(13),
                                                        ty: Type::Float,
                                                        op: Op::Extract(ValueId(10), 0),
                                                    },
                                                    Instruction {
                                                        id: ValueId(14),
                                                        ty: Type::Int,
                                                        op: Op::Intrinsic(
                                                            Intrinsic::ToInt,
                                                            vec![ValueId(13)],
                                                        ),
                                                    },
                                                    Instruction {
                                                        id: ValueId(15),
                                                        ty: Type::Bool,
                                                        op: Op::Binary(
                                                            BinaryOp::Equal,
                                                            ValueId(14),
                                                            ValueId(11),
                                                        ),
                                                    },
                                                ],
                                                result: ValueId(15),
                                            },
                                            otherwise: Block {
                                                body: vec![],
                                                result: ValueId(4),
                                            },
                                        },
                                    },
                                    // Identical second short-circuit must CSE with the first.
                                    Instruction {
                                        id: ValueId(16),
                                        ty: Type::Bool,
                                        op: Op::If {
                                            condition: ValueId(6),
                                            then: Block {
                                                body: vec![
                                                    Instruction {
                                                        id: ValueId(17),
                                                        ty: Type::Float,
                                                        op: Op::Extract(ValueId(8), 0),
                                                    },
                                                    Instruction {
                                                        id: ValueId(18),
                                                        ty: Type::Int,
                                                        op: Op::Intrinsic(
                                                            Intrinsic::ToInt,
                                                            vec![ValueId(17)],
                                                        ),
                                                    },
                                                    Instruction {
                                                        id: ValueId(19),
                                                        ty: Type::Bool,
                                                        op: Op::Binary(
                                                            BinaryOp::Equal,
                                                            ValueId(18),
                                                            ValueId(9),
                                                        ),
                                                    },
                                                ],
                                                result: ValueId(19),
                                            },
                                            otherwise: Block {
                                                body: vec![],
                                                result: ValueId(4),
                                            },
                                        },
                                    },
                                    // Nested loop must get distinct `Carried` and `Index`.
                                    Instruction {
                                        id: ValueId(20),
                                        ty: Type::Int,
                                        op: Op::Loop {
                                            count: 2,
                                            bound: Some(ValueId(0)),
                                            init: ValueId(9),
                                            until: None,
                                            body: Block {
                                                body: vec![
                                                    Instruction {
                                                        id: ValueId(21),
                                                        ty: Type::Int,
                                                        op: Op::Carried,
                                                    },
                                                    Instruction {
                                                        id: ValueId(22),
                                                        ty: Type::Int,
                                                        op: Op::Index,
                                                    },
                                                    Instruction {
                                                        id: ValueId(23),
                                                        ty: Type::Int,
                                                        op: Op::Binary(
                                                            BinaryOp::BitXor,
                                                            ValueId(21),
                                                            ValueId(22),
                                                        ),
                                                    },
                                                ],
                                                result: ValueId(23),
                                            },
                                        },
                                    },
                                    Instruction {
                                        id: ValueId(24),
                                        ty: Type::Float,
                                        op: Op::Intrinsic(Intrinsic::ToFloat, vec![ValueId(20)]),
                                    },
                                    Instruction {
                                        id: ValueId(25),
                                        ty: Type::Bool,
                                        op: Op::Binary(BinaryOp::Or, ValueId(12), ValueId(16)),
                                    },
                                    Instruction {
                                        id: ValueId(26),
                                        ty: Type::Float,
                                        op: Op::If {
                                            condition: ValueId(25),
                                            then: Block {
                                                body: vec![],
                                                result: ValueId(24),
                                            },
                                            otherwise: Block {
                                                body: vec![],
                                                result: ValueId(2),
                                            },
                                        },
                                    },
                                    Instruction {
                                        id: ValueId(27),
                                        ty: Type::Float,
                                        op: Op::Extract(ValueId(8), 1),
                                    },
                                    Instruction {
                                        id: ValueId(28),
                                        ty: Type::Vec2,
                                        op: Op::Construct(vec![ValueId(26), ValueId(27)]),
                                    },
                                ],
                                result: ValueId(28),
                            },
                        },
                    },
                ],
                results: vec![ValueId(7)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        };
        let optimized = optimize(module);
        let validated = crate::validate(optimized).expect("optimized IR must validate");
        // Constant `vec2(-0.0, 1.0)` must fold with `-0.0` sign preserved.
        assert!(validated.entry.body.iter().any(|i| matches!(
            i.op,
            Op::Const(Value::Vec2([x, y])) if x == 0.0 && x.is_sign_negative() && y == 1.0
        )));
        let outer_body = validated
            .entry
            .body
            .iter()
            .find_map(|i| match &i.op {
                Op::Loop { body, .. } => Some(&body.body),
                _ => None,
            })
            .expect("outer loop present");
        let outer_carried = outer_body
            .iter()
            .filter(|i| matches!(i.op, Op::Carried))
            .count();
        let outer_index = outer_body
            .iter()
            .filter(|i| matches!(i.op, Op::Index))
            .count();
        assert_eq!(outer_carried, 1, "duplicate Carried in same loop must CSE");
        assert_eq!(outer_index, 1, "duplicate Index in same loop must CSE");
        // Both short-circuit `if`s folded into one CSE'd `And`, leaving only the final `if`.
        let if_count = outer_body
            .iter()
            .filter(|i| matches!(i.op, Op::If { .. }))
            .count();
        assert_eq!(
            if_count, 1,
            "short-circuit ifs with outer const false and ToInt must fold and CSE"
        );
        // `can_fail` must accurately distinguish failing vs total integer ops.
        assert!(can_fail(Type::Int, &Op::Unary(UnaryOp::Neg, ValueId(0))));
        assert!(can_fail(
            Type::Int,
            &Op::Intrinsic(Intrinsic::Udiv, vec![ValueId(0), ValueId(1)])
        ));
        assert!(!can_fail(
            Type::Int,
            &Op::Intrinsic(Intrinsic::ToInt, vec![ValueId(0)])
        ));
        assert!(!can_fail(
            Type::Int,
            &Op::Binary(BinaryOp::BitAnd, ValueId(0), ValueId(1))
        ));
    }

    #[test]
    fn reuse_live_loads_replaces_redundant_part_only_when_parent_survives_sweep() {
        let pair_ty = Type::Struct(0);
        let pair_def = StructDef {
            name: "Pair".into(),
            fields: vec![
                crate::Field {
                    name: "a".into(),
                    ty: Type::Float,
                },
                crate::Field {
                    name: "b".into(),
                    ty: Type::Float,
                },
            ],
            element: None,
        };
        let structs = vec![pair_def];
        let pair_schema = crate::schema_of(pair_ty, &structs).unwrap();
        let make_module = |keep_whole: bool, is_memory: bool| Module {
            manifest: Manifest {
                id: "test.reuse_loads@1".parse().unwrap(),
                mode: if is_memory { Mode::Scan } else { Mode::Map },
                requires: [Capability::FieldRead, Capability::FieldWrite]
                    .into_iter()
                    .collect(),
                inputs: if is_memory {
                    vec![
                        Port {
                            name: "xs".into(),
                            ty: PortType {
                                shape: crate::Shape::Rows,
                                schema: crate::schema_of(Type::Float, &structs).unwrap(),
                                element: Type::Float,
                            },
                        },
                        Port {
                            name: "pairs".into(),
                            ty: PortType {
                                shape: crate::Shape::Rows,
                                schema: pair_schema.clone(),
                                element: pair_ty,
                            },
                        },
                    ]
                } else {
                    vec![Port {
                        name: "pairs".into(),
                        ty: PortType {
                            shape: crate::Shape::Rows,
                            schema: pair_schema.clone(),
                            element: pair_ty,
                        },
                    }]
                },
                params: vec![],
                outputs: if keep_whole {
                    vec![
                        Port {
                            name: "out".into(),
                            ty: PortType {
                                shape: crate::Shape::Rows,
                                schema: pair_schema.clone(),
                                element: pair_ty,
                            },
                        },
                        Port {
                            name: if is_memory { "pairs" } else { "kept" }.into(),
                            ty: PortType {
                                shape: crate::Shape::Rows,
                                schema: pair_schema.clone(),
                                element: pair_ty,
                            },
                        },
                    ]
                } else {
                    vec![Port {
                        name: "out".into(),
                        ty: PortType {
                            shape: crate::Shape::Rows,
                            schema: crate::schema_of(Type::Float, &structs).unwrap(),
                            element: Type::Float,
                        },
                    }]
                },
                memories: if is_memory {
                    vec!["pairs".into()]
                } else {
                    vec![]
                },
                budget: crate::DEFAULT_BUDGET,
            },
            structs: structs.clone(),
            functions: vec![],
            entry: Function {
                name: "compute".into(),
                args: vec![],
                body: if keep_whole {
                    let pair_input = u32::from(is_memory);
                    vec![
                        Instruction {
                            id: ValueId(0),
                            ty: Type::Int,
                            op: Op::Element,
                        },
                        Instruction {
                            id: ValueId(1),
                            ty: pair_ty,
                            op: Op::At(pair_input, ValueId(0)),
                        },
                        Instruction {
                            id: ValueId(2),
                            ty: Type::Float,
                            op: Op::Part {
                                input: pair_input,
                                at: Some(ValueId(0)),
                                path: vec![Step::Field(0)],
                            },
                        },
                        Instruction {
                            id: ValueId(3),
                            ty: Type::Float,
                            op: Op::Extract(ValueId(1), 1),
                        },
                        Instruction {
                            id: ValueId(4),
                            ty: Type::Float,
                            op: Op::Binary(BinaryOp::Add, ValueId(2), ValueId(3)),
                        },
                        Instruction {
                            id: ValueId(5),
                            ty: pair_ty,
                            op: Op::Construct(vec![ValueId(4), ValueId(3)]),
                        },
                    ]
                } else {
                    vec![
                        Instruction {
                            id: ValueId(0),
                            ty: Type::Int,
                            op: Op::Element,
                        },
                        Instruction {
                            id: ValueId(1),
                            ty: pair_ty,
                            op: Op::At(0, ValueId(0)),
                        },
                        Instruction {
                            id: ValueId(2),
                            ty: Type::Float,
                            op: Op::Extract(ValueId(1), 0),
                        },
                    ]
                },
                results: if keep_whole && !is_memory {
                    vec![ValueId(5), ValueId(1)]
                } else if keep_whole {
                    vec![ValueId(5)]
                } else {
                    vec![ValueId(2)]
                },
                bindings: vec![],
            },
            merge: None,
            init: is_memory.then(|| Function {
                name: "init".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.0)),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: pair_ty,
                        op: Op::Construct(vec![ValueId(0), ValueId(0)]),
                    },
                ],
                results: vec![ValueId(1)],
                bindings: vec![],
            }),
        };

        // 1. Live whole load: redundant `Op::Part` collapses to `Op::Extract`.
        let live = crate::validate(optimize(make_module(true, false))).unwrap();
        assert!(
            live.entry
                .body
                .iter()
                .all(|i| !matches!(i.op, Op::Part { .. })),
            "redundant Part must become Extract when whole At survived sweep: {:?}",
            live.entry.body
        );

        // 2. Dead whole load: `narrowed` + `sweep` still drop the whole `Op::At`.
        let narrowed = crate::validate(optimize(make_module(false, false))).unwrap();
        assert!(
            narrowed
                .entry
                .body
                .iter()
                .all(|i| !matches!(i.op, Op::At(..))),
            "dead whole At must stay swept: {:?}",
            narrowed.entry.body
        );
        assert!(
            narrowed
                .entry
                .body
                .iter()
                .any(|i| matches!(i.op, Op::Part { .. })),
            "narrowed Part must remain when whole At was dead"
        );

        // 3. Memory input: `Op::Part` is never rewritten across mutable memory.
        let mem = crate::validate(optimize(make_module(true, true))).unwrap();
        assert!(
            mem.entry
                .body
                .iter()
                .any(|i| matches!(i.op, Op::Part { .. })),
            "memory input must not rewrite Part into Extract"
        );
    }
}
