//! Branch-oriented exact IR optimizations:
//!
//! 1. **Constant-selector function specialization** ([`specialize_const_args`]):
//!    When a call passes constant `Int` or `Bool` literal argument(s) into
//!    parameters that drive `if`/`match` branches inside the callee, specialize
//!    the callee on those constants so dead arms fold away instead of being
//!    carried at every call site.
//! 2. **Branch-carried struct narrowing** ([`narrow_branch_structs`]):
//!    - Factors invariant fields out of `if`/`match` branches whose arms all
//!      construct the same struct with only one varying field, narrowing the
//!      branch join to that single field's type.
//!    - Pushes single-field `Op::Extract` projections into fault-free struct
//!      branches when the branch value is unnamed and read through one field.
//!
//! Every rewrite preserves bit-identical arithmetic, evaluation order, trace
//! bindings, and failure semantics.

use std::collections::{HashMap, HashSet};

use crate::optimize::{Ctx, callees_first, can_fail, highest, size};
use crate::{Block, Function, Instruction, Op, Step, StructDef, Type, Value, ValueId};

/// Maximum specialized helper functions created in one module.
const MAX_SPEC_FUNCTIONS: usize = 64;

/// Maximum combined instruction count of specialized helpers added to a module.
const MAX_SPEC_TOTAL_INSTS: usize = 12_000;

/// Bit-exact specialization key for a constant `Int` or `Bool` argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ConstArg {
    Int(i32),
    Bool(bool),
}

impl ConstArg {
    fn from_value(v: &Value) -> Option<Self> {
        match *v {
            Value::Int(n) => Some(Self::Int(n)),
            Value::Bool(b) => Some(Self::Bool(b)),
            _ => None,
        }
    }

    fn to_value(self) -> Value {
        match self {
            Self::Int(n) => Value::Int(n),
            Self::Bool(b) => Value::Bool(b),
        }
    }
}

/// Bit-exact description of a pure literal expression built from `Op::Const`
/// and `Op::Construct` of literals (for factoring identical constants like
/// `vec3(1.0, 1.0, 1.0)` out of struct-returning branches).
#[derive(Clone, Debug)]
enum ConstExpr {
    Lit {
        ty: Type,
        words: Vec<u32>,
        value: Value,
    },
    Construct {
        ty: Type,
        parts: Vec<ConstExpr>,
    },
}

impl PartialEq for ConstExpr {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Lit {
                    ty: t1, words: w1, ..
                },
                Self::Lit {
                    ty: t2, words: w2, ..
                },
            ) => t1 == t2 && w1 == w2,
            (Self::Construct { ty: t1, parts: p1 }, Self::Construct { ty: t2, parts: p2 }) => {
                t1 == t2 && p1 == p2
            }
            _ => false,
        }
    }
}

impl Eq for ConstExpr {}

impl ConstExpr {
    fn emit(&self, next_id: &mut u32, out: &mut Vec<Instruction>) -> ValueId {
        match self {
            Self::Lit { ty, value, .. } => {
                let id = ValueId(*next_id);
                *next_id += 1;
                out.push(Instruction {
                    id,
                    ty: *ty,
                    op: Op::Const(value.clone()),
                });
                id
            }
            Self::Construct { ty, parts } => {
                let ids: Vec<ValueId> = parts.iter().map(|p| p.emit(next_id, out)).collect();
                let id = ValueId(*next_id);
                *next_id += 1;
                out.push(Instruction {
                    id,
                    ty: *ty,
                    op: Op::Construct(ids),
                });
                id
            }
        }
    }
}

/// Returns a bitmask of `Int`/`Bool` parameter indices (`0..64`) of `function`
/// that directly or transitively drive an `Op::If` condition or `Op::Match`
/// scrutinee (including through calls to earlier functions in `branch_masks`).
fn compute_branch_arg_mask(function: &Function, branch_masks: &[u64]) -> u64 {
    fn walk(
        body: &[Instruction],
        branch_masks: &[u64],
        deps: &mut HashMap<u32, u64>,
        mask: &mut u64,
    ) {
        for inst in body {
            let dep = match &inst.op {
                Op::Arg(p) if *p < 64 && matches!(inst.ty, Type::Int | Type::Bool) => 1u64 << *p,
                Op::Unary(_, a) => deps.get(&a.0).copied().unwrap_or(0),
                Op::Binary(_, a, b) => {
                    deps.get(&a.0).copied().unwrap_or(0) | deps.get(&b.0).copied().unwrap_or(0)
                }
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    let cdep = deps.get(&condition.0).copied().unwrap_or(0);
                    *mask |= cdep;
                    walk(&then.body, branch_masks, deps, mask);
                    walk(&otherwise.body, branch_masks, deps, mask);
                    if matches!(inst.ty, Type::Int | Type::Bool) {
                        cdep | deps.get(&then.result.0).copied().unwrap_or(0)
                            | deps.get(&otherwise.result.0).copied().unwrap_or(0)
                    } else {
                        0
                    }
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    let sdep = deps.get(&scrutinee.0).copied().unwrap_or(0);
                    *mask |= sdep;
                    let mut out_dep = sdep;
                    for (_, arm) in arms {
                        walk(&arm.body, branch_masks, deps, mask);
                        out_dep |= deps.get(&arm.result.0).copied().unwrap_or(0);
                    }
                    walk(&otherwise.body, branch_masks, deps, mask);
                    out_dep |= deps.get(&otherwise.result.0).copied().unwrap_or(0);
                    if matches!(inst.ty, Type::Int | Type::Bool) {
                        out_dep
                    } else {
                        0
                    }
                }
                Op::Call(callee, args) => {
                    let sub_mask = branch_masks.get(*callee as usize).copied().unwrap_or(0);
                    if sub_mask != 0 {
                        for (slot, arg) in args.iter().enumerate() {
                            if slot < 64 && (sub_mask & (1u64 << slot)) != 0 {
                                *mask |= deps.get(&arg.0).copied().unwrap_or(0);
                            }
                        }
                    }
                    0
                }
                op => {
                    op.for_each_block(|block| walk(&block.body, branch_masks, deps, mask));
                    0
                }
            };
            if dep != 0 {
                deps.insert(inst.id.0, dep);
            }
        }
    }

    let mut deps = HashMap::new();
    let mut mask = 0u64;
    walk(&function.body, branch_masks, &mut deps, &mut mask);
    mask
}

/// Whether `body` contains a call passing a constant `Int`/`Bool` argument into
/// a callee parameter marked in `branch_masks`.
fn has_const_branch_call(body: &[Instruction], branch_masks: &[u64]) -> bool {
    fn walk(body: &[Instruction], branch_masks: &[u64], consts: &HashSet<u32>) -> bool {
        let mut local = consts.clone();
        for inst in body {
            if let Op::Const(val) = &inst.op
                && ConstArg::from_value(val).is_some()
            {
                local.insert(inst.id.0);
            }
            if let Op::Call(callee, args) = &inst.op {
                let mask = branch_masks.get(*callee as usize).copied().unwrap_or(0);
                if mask != 0
                    && args.iter().enumerate().any(|(slot, a)| {
                        slot < 64 && (mask & (1u64 << slot)) != 0 && local.contains(&a.0)
                    })
                {
                    return true;
                }
            }
            if inst.op.any_block(|b| walk(&b.body, branch_masks, &local)) {
                return true;
            }
        }
        false
    }
    walk(body, branch_masks, &HashSet::new())
}

/// Struct words carried through branches of a single function body.
fn fn_carried_words(structs: &[StructDef], body: &[Instruction]) -> u64 {
    let mut total = 0u64;
    for inst in body {
        let own = match (&inst.op, inst.ty) {
            (
                Op::If { .. } | Op::Match { .. } | Op::Loop { .. } | Op::Each { .. },
                Type::Struct(_),
            ) => crate::words(structs, inst.ty) as u64,
            _ => 0,
        };
        total = total.saturating_add(own);
        inst.op.for_each_block(|b| {
            total = total.saturating_add(fn_carried_words(structs, &b.body));
        });
    }
    total
}

/// Builds a specialized clone of `callee` with constant arguments substituted
/// and dropped from its parameter list.
fn build_specialized(callee: &Function, spec_pairs: &[(u32, ConstArg)], name: String) -> Function {
    let spec_map: HashMap<u32, Value> = spec_pairs
        .iter()
        .map(|&(slot, val)| (slot, val.to_value()))
        .collect();
    let mut new_args = Vec::with_capacity(callee.args.len().saturating_sub(spec_pairs.len()));
    let mut remap: Vec<Option<u32>> = Vec::with_capacity(callee.args.len());
    for (i, &ty) in callee.args.iter().enumerate() {
        if spec_map.contains_key(&(i as u32)) {
            remap.push(None);
        } else {
            let new_idx = new_args.len() as u32;
            new_args.push(ty);
            remap.push(Some(new_idx));
        }
    }

    fn rewrite_body(
        body: &[Instruction],
        spec_map: &HashMap<u32, Value>,
        remap: &[Option<u32>],
    ) -> Vec<Instruction> {
        body.iter()
            .map(|inst| {
                let op = match &inst.op {
                    Op::Arg(slot) => {
                        if let Some(val) = spec_map.get(slot) {
                            Op::Const(val.clone())
                        } else {
                            let new_slot = remap
                                .get(*slot as usize)
                                .and_then(|s| *s)
                                .expect("non-specialized arg has remapped slot");
                            Op::Arg(new_slot)
                        }
                    }
                    Op::If {
                        condition,
                        then,
                        otherwise,
                    } => Op::If {
                        condition: *condition,
                        then: Block {
                            body: rewrite_body(&then.body, spec_map, remap),
                            result: then.result,
                        },
                        otherwise: Block {
                            body: rewrite_body(&otherwise.body, spec_map, remap),
                            result: otherwise.result,
                        },
                    },
                    Op::Match {
                        scrutinee,
                        arms,
                        otherwise,
                    } => Op::Match {
                        scrutinee: *scrutinee,
                        arms: arms
                            .iter()
                            .map(|(vals, b)| {
                                (
                                    vals.clone(),
                                    Block {
                                        body: rewrite_body(&b.body, spec_map, remap),
                                        result: b.result,
                                    },
                                )
                            })
                            .collect(),
                        otherwise: Block {
                            body: rewrite_body(&otherwise.body, spec_map, remap),
                            result: otherwise.result,
                        },
                    },
                    Op::Loop {
                        count,
                        bound,
                        init,
                        until,
                        body,
                    } => Op::Loop {
                        count: *count,
                        bound: *bound,
                        init: *init,
                        until: until.as_ref().map(|b| Block {
                            body: rewrite_body(&b.body, spec_map, remap),
                            result: b.result,
                        }),
                        body: Block {
                            body: rewrite_body(&body.body, spec_map, remap),
                            result: body.result,
                        },
                    },
                    Op::Each { count, body } => Op::Each {
                        count: *count,
                        body: Block {
                            body: rewrite_body(&body.body, spec_map, remap),
                            result: body.result,
                        },
                    },
                    Op::Lanes { body } => Op::Lanes {
                        body: Block {
                            body: rewrite_body(&body.body, spec_map, remap),
                            result: body.result,
                        },
                    },
                    other => other.clone(),
                };
                Instruction {
                    id: inst.id,
                    ty: inst.ty,
                    op,
                }
            })
            .collect()
    }

    Function {
        name,
        args: new_args,
        body: rewrite_body(&callee.body, &spec_map, &remap),
        results: callee.results.clone(),
        bindings: callee.bindings.clone(),
    }
}

type SpecKey = (u32, Vec<(u32, ConstArg)>);

struct SpecState<'a> {
    structs: &'a [StructDef],
    memories: &'a [bool],
    functions: Vec<Function>,
    writers: Vec<bool>,
    branch_masks: Vec<u64>,
    cache: HashMap<SpecKey, Option<u32>>,
    created: usize,
    total_insts: usize,
    pending: Vec<usize>,
    changed: bool,
}

impl<'a> SpecState<'a> {
    fn rewrite_body(&mut self, body: &mut [Instruction], consts: &HashMap<u32, ConstArg>) {
        let mut local_consts = consts.clone();
        for inst in body.iter_mut() {
            if let Op::Const(val) = &inst.op
                && let Some(c) = ConstArg::from_value(val)
            {
                local_consts.insert(inst.id.0, c);
            }
            if let Op::Call(callee, args) = &inst.op {
                let callee_idx = *callee as usize;
                let mask = self.branch_masks.get(callee_idx).copied().unwrap_or(0);
                if mask != 0 {
                    let mut spec_pairs = Vec::new();
                    for (slot, arg) in args.iter().enumerate() {
                        if slot < 64
                            && (mask & (1u64 << slot)) != 0
                            && let Some(&c) = local_consts.get(&arg.0)
                        {
                            spec_pairs.push((slot as u32, c));
                        }
                    }
                    if !spec_pairs.is_empty()
                        && let Some(spec_id) = self.get_or_create(*callee, &spec_pairs)
                    {
                        let spec_slots: HashSet<u32> = spec_pairs.iter().map(|&(s, _)| s).collect();
                        let kept_args: Vec<ValueId> = args
                            .iter()
                            .enumerate()
                            .filter(|(slot, _)| !spec_slots.contains(&(*slot as u32)))
                            .map(|(_, &a)| a)
                            .collect();
                        inst.op = Op::Call(spec_id, kept_args);
                        self.changed = true;
                    }
                }
            }
            for block in inst.op.blocks_mut() {
                self.rewrite_body(&mut block.body, &local_consts);
            }
        }
    }

    fn get_or_create(&mut self, callee: u32, spec_pairs: &[(u32, ConstArg)]) -> Option<u32> {
        let key = (callee, spec_pairs.to_vec());
        if let Some(&cached) = self.cache.get(&key) {
            return cached;
        }
        if self.created >= MAX_SPEC_FUNCTIONS || self.total_insts >= MAX_SPEC_TOTAL_INSTS {
            return None;
        }
        let orig = &self.functions[callee as usize];
        let orig_size = size(&orig.body);
        let orig_carried = fn_carried_words(self.structs, &orig.body);

        let name = format!("{}~c{}", orig.name, self.created);
        let candidate = build_specialized(orig, spec_pairs, name);
        let ctx = Ctx {
            structs: self.structs,
            writers: &self.writers,
            memories: self.memories,
        };
        let optimized = ctx.function(&candidate);
        let spec_size = size(&optimized.body);
        let spec_carried = fn_carried_words(self.structs, &optimized.body);

        let exposes_const_branch_call =
            orig_size <= 64 && has_const_branch_call(&optimized.body, &self.branch_masks);
        let wins = spec_carried < orig_carried
            || spec_size * 4 < orig_size * 3
            || exposes_const_branch_call;
        if !wins || self.total_insts.saturating_add(spec_size) > MAX_SPEC_TOTAL_INSTS {
            self.cache.insert(key, None);
            return None;
        }

        let new_id = self.functions.len() as u32;
        let new_mask = compute_branch_arg_mask(&optimized, &self.branch_masks);
        let new_writer = self.writers.get(callee as usize).copied().unwrap_or(false);
        self.functions.push(optimized);
        self.writers.push(new_writer);
        self.branch_masks.push(new_mask);
        self.created += 1;
        self.total_insts = self.total_insts.saturating_add(spec_size);
        self.pending.push(new_id as usize);
        self.cache.insert(key, Some(new_id));
        Some(new_id)
    }
}

/// Specializes calls passing constant `Int`/`Bool` selector arguments into
/// helper functions whose branches test those arguments, propagating
/// transitively top-down and restoring topological callee-first order.
pub(crate) fn specialize_const_args(
    structs: &[StructDef],
    memories: &[bool],
    functions: Vec<Function>,
    mut entry: Function,
    mut merge: Option<Function>,
    mut init: Option<Function>,
) -> (Vec<Function>, Function, Option<Function>, Option<Function>) {
    if functions.is_empty() {
        return (functions, entry, merge, init);
    }
    let writers = crate::validate::writers(&functions);
    let mut branch_masks = Vec::with_capacity(functions.len());
    for f in &functions {
        let mask = compute_branch_arg_mask(f, &branch_masks);
        branch_masks.push(mask);
    }
    if branch_masks.iter().all(|&m| m == 0) {
        return (functions, entry, merge, init);
    }

    let orig_len = functions.len();
    let mut state = SpecState {
        structs,
        memories,
        functions,
        writers,
        branch_masks,
        cache: HashMap::new(),
        created: 0,
        total_insts: 0,
        pending: Vec::new(),
        changed: false,
    };

    let empty = HashMap::new();
    state.rewrite_body(&mut entry.body, &empty);
    if let Some(ref mut f) = merge {
        state.rewrite_body(&mut f.body, &empty);
    }
    if let Some(ref mut f) = init {
        state.rewrite_body(&mut f.body, &empty);
    }
    // Walk original functions top-down (callers before callees), plus any newly
    // specialized functions that may expose new constant arguments to deeper callees.
    for idx in (0..orig_len).rev() {
        let mut body = std::mem::take(&mut state.functions[idx].body);
        state.rewrite_body(&mut body, &empty);
        state.functions[idx].body = body;
    }
    while let Some(idx) = state.pending.pop() {
        let mut body = std::mem::take(&mut state.functions[idx].body);
        state.rewrite_body(&mut body, &empty);
        state.functions[idx].body = body;
    }

    if !state.changed {
        return (state.functions, entry, merge, init);
    }

    let mut points = vec![entry];
    let has_merge = merge.is_some();
    if let Some(f) = merge {
        points.push(f);
    }
    let has_init = init.is_some();
    if let Some(f) = init {
        points.push(f);
    }
    let (ordered, mut points) = callees_first(state.functions, points);
    let mut iter = points.drain(..);
    let entry = iter.next().expect("entry");
    let merge = has_merge.then(|| iter.next().expect("merge"));
    let init = has_init.then(|| iter.next().expect("init"));
    (ordered, entry, merge, init)
}

// ---------------------------------------------------------------- branch-carried struct narrowing

pub(crate) type NarrowedBody = (Vec<Instruction>, Vec<ValueId>, Vec<(ValueId, String)>, bool);

fn has_struct_branch(body: &[Instruction]) -> bool {
    body.iter().any(|inst| {
        (matches!(inst.ty, Type::Struct(_)) && matches!(inst.op, Op::If { .. } | Op::Match { .. }))
            || inst.op.any_block(|b| has_struct_branch(&b.body))
    })
}

/// Narrows `Op::If` and `Op::Match` instructions yielding `Type::Struct` by:
/// 1. Factoring invariant struct fields out of arms when all arms construct the
///    struct and only a single field varies.
/// 2. Pushing single-field `Op::Extract` projections into fault-free branches
///    when the branch value is unnamed and consumed solely through one field.
///
/// Returns `(body, results, bindings, changed)`.
pub(crate) fn narrow_branch_structs(
    structs: &[StructDef],
    body: Vec<Instruction>,
    results: Vec<ValueId>,
    bindings: Vec<(ValueId, String)>,
    bound: &HashSet<u32>,
) -> NarrowedBody {
    if !has_struct_branch(&body) {
        return (body, results, bindings, false);
    }
    let mut next_id = highest(&body).saturating_add(1);
    let mut changed = false;

    // Pass B1: invariant struct-field factoring (bottom-up).
    let body = factor_body(structs, body, bound, &mut next_id, &mut changed);

    // Pass B2: single-field projection pushdown (single O(N) use-map over the
    // whole function, since ValueIds are unique across all nested blocks).
    let mut alias: HashMap<u32, ValueId> = HashMap::new();
    let body = if has_struct_branch(&body) {
        let mut uses: HashMap<u32, FieldUse> = HashMap::new();
        collect_uses(&body, &mut uses);
        for &r in &results {
            uses.entry(r.0).or_insert(FieldUse::None).record_other();
        }
        for &b in bound {
            uses.entry(b).or_insert(FieldUse::None).record_other();
        }
        let mut narrowed_branches: HashMap<u32, u32> = HashMap::new();
        pushdown_body(
            structs,
            body,
            &uses,
            &mut next_id,
            &mut narrowed_branches,
            &mut alias,
            &mut changed,
        )
    } else {
        body
    };

    if !changed {
        return (body, results, bindings, false);
    }
    let resolve = |mut id: ValueId| -> ValueId {
        while let Some(&mapped) = alias.get(&id.0) {
            id = mapped;
        }
        id
    };
    let body = if alias.is_empty() {
        body
    } else {
        remap_body(body, &alias)
    };
    let results = results.into_iter().map(resolve).collect();
    let bindings = bindings
        .into_iter()
        .map(|(id, name)| (resolve(id), name))
        .collect();
    (body, results, bindings, true)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum InvariantField {
    Outer(ValueId),
    Const(ConstExpr),
}

struct ArmConstruct {
    fields: Vec<ValueId>,
    local_defs: HashSet<u32>,
    local_consts: HashMap<u32, ConstExpr>,
}

fn inspect_arm_construct(block: &Block, expected_fields: usize) -> Option<ArmConstruct> {
    let mut local_defs = HashSet::new();
    let mut local_consts: HashMap<u32, ConstExpr> = HashMap::new();
    let mut result_fields: Option<Vec<ValueId>> = None;

    fn collect_defs(body: &[Instruction], defs: &mut HashSet<u32>) {
        for inst in body {
            defs.insert(inst.id.0);
            inst.op.for_each_block(|b| collect_defs(&b.body, defs));
        }
    }

    for inst in &block.body {
        local_defs.insert(inst.id.0);
        inst.op
            .for_each_block(|b| collect_defs(&b.body, &mut local_defs));
        match &inst.op {
            Op::Const(val) => {
                local_consts.insert(
                    inst.id.0,
                    ConstExpr::Lit {
                        ty: inst.ty,
                        words: val.words(),
                        value: val.clone(),
                    },
                );
            }
            Op::Construct(parts) => {
                if inst.id == block.result && parts.len() == expected_fields {
                    result_fields = Some(parts.clone());
                } else if parts.iter().all(|p| local_consts.contains_key(&p.0)) {
                    let cparts: Vec<ConstExpr> =
                        parts.iter().map(|p| local_consts[&p.0].clone()).collect();
                    local_consts.insert(
                        inst.id.0,
                        ConstExpr::Construct {
                            ty: inst.ty,
                            parts: cparts,
                        },
                    );
                }
            }
            _ => {}
        }
    }

    Some(ArmConstruct {
        fields: result_fields?,
        local_defs,
        local_consts,
    })
}

fn factor_block(
    structs: &[StructDef],
    block: Block,
    bound: &HashSet<u32>,
    next_id: &mut u32,
    changed: &mut bool,
) -> Block {
    Block {
        body: factor_body(structs, block.body, bound, next_id, changed),
        result: block.result,
    }
}

fn factor_body(
    structs: &[StructDef],
    body: Vec<Instruction>,
    bound: &HashSet<u32>,
    next_id: &mut u32,
    changed: &mut bool,
) -> Vec<Instruction> {
    let mut out = Vec::with_capacity(body.len());
    for inst in body {
        let Instruction { id, ty, op } = inst;
        let op = match op {
            Op::If {
                condition,
                then,
                otherwise,
            } => Op::If {
                condition,
                then: factor_block(structs, then, bound, next_id, changed),
                otherwise: factor_block(structs, otherwise, bound, next_id, changed),
            },
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => Op::Match {
                scrutinee,
                arms: arms
                    .into_iter()
                    .map(|(vals, b)| (vals, factor_block(structs, b, bound, next_id, changed)))
                    .collect(),
                otherwise: factor_block(structs, otherwise, bound, next_id, changed),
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
                until: until.map(|b| factor_block(structs, b, bound, next_id, changed)),
                body: factor_block(structs, body, bound, next_id, changed),
            },
            Op::Each { count, body } => Op::Each {
                count,
                body: factor_block(structs, body, bound, next_id, changed),
            },
            Op::Lanes { body } => Op::Lanes {
                body: factor_block(structs, body, bound, next_id, changed),
            },
            other => other,
        };

        if let Type::Struct(s_idx) = ty
            && !bound.contains(&id.0)
            && matches!(op, Op::If { .. } | Op::Match { .. })
            && let Some(s_def) = structs.get(s_idx as usize)
            && s_def.fields.len() >= 2
            && let Some(factored) = try_factor_branch(structs, s_def, id, ty, &op, next_id)
        {
            *changed = true;
            out.extend(factored);
            continue;
        }
        out.push(Instruction { id, ty, op });
    }
    out
}

fn try_factor_branch(
    structs: &[StructDef],
    s_def: &StructDef,
    orig_id: ValueId,
    struct_ty: Type,
    op: &Op,
    next_id: &mut u32,
) -> Option<Vec<Instruction>> {
    let field_count = s_def.fields.len();
    let arm_blocks: Vec<&Block> = match op {
        Op::If {
            then, otherwise, ..
        } => vec![then, otherwise],
        Op::Match {
            arms, otherwise, ..
        } => arms
            .iter()
            .map(|(_, b)| b)
            .chain(std::iter::once(otherwise))
            .collect(),
        _ => return None,
    };

    let inspected: Vec<ArmConstruct> = arm_blocks
        .iter()
        .map(|b| inspect_arm_construct(b, field_count))
        .collect::<Option<Vec<_>>>()?;

    let mut invariants: Vec<Option<InvariantField>> = vec![None; field_count];
    let mut varying: Vec<usize> = Vec::new();
    for (fi, slot) in invariants.iter_mut().enumerate() {
        let first_val = inspected[0].fields[fi];
        let all_same_outer = !inspected[0].local_defs.contains(&first_val.0)
            && inspected
                .iter()
                .all(|arm| arm.fields[fi] == first_val && !arm.local_defs.contains(&first_val.0));
        if all_same_outer {
            *slot = Some(InvariantField::Outer(first_val));
            continue;
        }
        if let Some(first_const) = inspected[0].local_consts.get(&first_val.0)
            && inspected
                .iter()
                .all(|arm| arm.local_consts.get(&arm.fields[fi].0) == Some(first_const))
        {
            *slot = Some(InvariantField::Const(first_const.clone()));
            continue;
        }
        varying.push(fi);
    }

    if varying.len() != 1 {
        return None;
    }
    let vf = varying[0];
    let vf_ty = s_def.fields[vf].ty;
    if crate::words(structs, vf_ty) >= crate::words(structs, struct_ty) {
        return None;
    }

    let narrow_id = ValueId(*next_id);
    *next_id += 1;
    let narrowed_op = match op {
        Op::If {
            condition,
            then,
            otherwise,
        } => Op::If {
            condition: *condition,
            then: Block {
                body: then.body.clone(),
                result: inspected[0].fields[vf],
            },
            otherwise: Block {
                body: otherwise.body.clone(),
                result: inspected[1].fields[vf],
            },
        },
        Op::Match {
            scrutinee,
            arms,
            otherwise,
        } => {
            let new_arms = arms
                .iter()
                .enumerate()
                .map(|(idx, (vals, b))| {
                    (
                        vals.clone(),
                        Block {
                            body: b.body.clone(),
                            result: inspected[idx].fields[vf],
                        },
                    )
                })
                .collect();
            let last = inspected.len() - 1;
            Op::Match {
                scrutinee: *scrutinee,
                arms: new_arms,
                otherwise: Block {
                    body: otherwise.body.clone(),
                    result: inspected[last].fields[vf],
                },
            }
        }
        _ => return None,
    };

    let mut emitted = Vec::with_capacity(field_count + 2);
    emitted.push(Instruction {
        id: narrow_id,
        ty: vf_ty,
        op: narrowed_op,
    });
    let mut rebuilt_fields = Vec::with_capacity(field_count);
    for (fi, inv) in invariants.iter().enumerate() {
        if fi == vf {
            rebuilt_fields.push(narrow_id);
        } else {
            match inv.as_ref().expect("non-varying field is invariant") {
                InvariantField::Outer(v) => rebuilt_fields.push(*v),
                InvariantField::Const(expr) => {
                    rebuilt_fields.push(expr.emit(next_id, &mut emitted));
                }
            }
        }
    }
    emitted.push(Instruction {
        id: orig_id,
        ty: struct_ty,
        op: Op::Construct(rebuilt_fields),
    });
    Some(emitted)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FieldUse {
    None,
    Only(u32),
    Other,
}

impl FieldUse {
    fn record_extract(&mut self, field: u32) {
        *self = match *self {
            Self::None => Self::Only(field),
            Self::Only(f) if f == field => Self::Only(field),
            _ => Self::Other,
        };
    }

    fn record_other(&mut self) {
        *self = Self::Other;
    }
}

fn collect_uses(body: &[Instruction], uses: &mut HashMap<u32, FieldUse>) {
    for inst in body {
        match &inst.op {
            Op::Extract(src, field) => {
                uses.entry(src.0)
                    .or_insert(FieldUse::None)
                    .record_extract(*field);
            }
            other => {
                other.for_each_operand(|opnd| {
                    uses.entry(opnd.0).or_insert(FieldUse::None).record_other();
                });
                other.for_each_block(|block| {
                    collect_uses(&block.body, uses);
                    uses.entry(block.result.0)
                        .or_insert(FieldUse::None)
                        .record_other();
                });
            }
        }
    }
}

/// Conservative fault-freedom check: an arm with no failing ops and no calls
/// cannot hide a failure when unused sibling fields are swept away.
fn block_can_fail(block: &Block) -> bool {
    block.body.iter().any(|inst| {
        can_fail(inst.ty, &inst.op)
            || matches!(inst.op, Op::Call(..))
            || inst.op.any_block(block_can_fail)
    })
}

fn pushdown_block(
    structs: &[StructDef],
    block: Block,
    uses: &HashMap<u32, FieldUse>,
    next_id: &mut u32,
    narrowed_branches: &mut HashMap<u32, u32>,
    alias: &mut HashMap<u32, ValueId>,
    changed: &mut bool,
) -> Block {
    let body = pushdown_body(
        structs,
        block.body,
        uses,
        next_id,
        narrowed_branches,
        alias,
        changed,
    );
    let mut res = block.result;
    while let Some(&mapped) = alias.get(&res.0) {
        res = mapped;
    }
    Block { body, result: res }
}

fn pushdown_body(
    structs: &[StructDef],
    body: Vec<Instruction>,
    uses: &HashMap<u32, FieldUse>,
    next_id: &mut u32,
    narrowed_branches: &mut HashMap<u32, u32>,
    alias: &mut HashMap<u32, ValueId>,
    changed: &mut bool,
) -> Vec<Instruction> {
    let mut out = Vec::with_capacity(body.len());

    for inst in body {
        let Instruction { id, mut ty, mut op } = inst;

        if let Op::Extract(src, field) = op
            && narrowed_branches.get(&src.0) == Some(&field)
        {
            alias.insert(id.0, src);
            continue;
        }

        // Recurse into nested blocks first.
        op = match op {
            Op::If {
                condition,
                then,
                otherwise,
            } => Op::If {
                condition,
                then: pushdown_block(
                    structs,
                    then,
                    uses,
                    next_id,
                    narrowed_branches,
                    alias,
                    changed,
                ),
                otherwise: pushdown_block(
                    structs,
                    otherwise,
                    uses,
                    next_id,
                    narrowed_branches,
                    alias,
                    changed,
                ),
            },
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => Op::Match {
                scrutinee,
                arms: arms
                    .into_iter()
                    .map(|(vals, b)| {
                        (
                            vals,
                            pushdown_block(
                                structs,
                                b,
                                uses,
                                next_id,
                                narrowed_branches,
                                alias,
                                changed,
                            ),
                        )
                    })
                    .collect(),
                otherwise: pushdown_block(
                    structs,
                    otherwise,
                    uses,
                    next_id,
                    narrowed_branches,
                    alias,
                    changed,
                ),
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
                until: until.map(|b| {
                    pushdown_block(structs, b, uses, next_id, narrowed_branches, alias, changed)
                }),
                body: pushdown_block(
                    structs,
                    body,
                    uses,
                    next_id,
                    narrowed_branches,
                    alias,
                    changed,
                ),
            },
            Op::Each { count, body } => Op::Each {
                count,
                body: pushdown_block(
                    structs,
                    body,
                    uses,
                    next_id,
                    narrowed_branches,
                    alias,
                    changed,
                ),
            },
            Op::Lanes { body } => Op::Lanes {
                body: pushdown_block(
                    structs,
                    body,
                    uses,
                    next_id,
                    narrowed_branches,
                    alias,
                    changed,
                ),
            },
            other => other,
        };

        if let Type::Struct(s_idx) = ty
            && matches!(op, Op::If { .. } | Op::Match { .. })
            && let Some(&FieldUse::Only(field)) = uses.get(&id.0)
            && let Some(s_def) = structs.get(s_idx as usize)
            && let Some(field_def) = s_def.fields.get(field as usize)
            && crate::words(structs, field_def.ty) < crate::words(structs, ty)
        {
            let fault_free = match &op {
                Op::If {
                    then, otherwise, ..
                } => !block_can_fail(then) && !block_can_fail(otherwise),
                Op::Match {
                    arms, otherwise, ..
                } => !block_can_fail(otherwise) && arms.iter().all(|(_, b)| !block_can_fail(b)),
                _ => false,
            };
            if fault_free {
                let field_ty = field_def.ty;
                let append_extract = |mut block: Block, next_id: &mut u32| -> Block {
                    let ext_id = ValueId(*next_id);
                    *next_id += 1;
                    let old_res = block.result;
                    block.body.push(Instruction {
                        id: ext_id,
                        ty: field_ty,
                        op: Op::Extract(old_res, field),
                    });
                    block.result = ext_id;
                    block
                };
                op = match op {
                    Op::If {
                        condition,
                        then,
                        otherwise,
                    } => Op::If {
                        condition,
                        then: append_extract(then, next_id),
                        otherwise: append_extract(otherwise, next_id),
                    },
                    Op::Match {
                        scrutinee,
                        arms,
                        otherwise,
                    } => Op::Match {
                        scrutinee,
                        arms: arms
                            .into_iter()
                            .map(|(vals, b)| (vals, append_extract(b, next_id)))
                            .collect(),
                        otherwise: append_extract(otherwise, next_id),
                    },
                    other => other,
                };
                ty = field_ty;
                narrowed_branches.insert(id.0, field);
                *changed = true;
            }
        }

        out.push(Instruction { id, ty, op });
    }
    out
}

fn remap_id(mut id: ValueId, alias: &HashMap<u32, ValueId>) -> ValueId {
    while let Some(&mapped) = alias.get(&id.0) {
        id = mapped;
    }
    id
}

fn remap_body(body: Vec<Instruction>, alias: &HashMap<u32, ValueId>) -> Vec<Instruction> {
    body.into_iter()
        .map(|mut inst| {
            inst.op = remap_op(inst.op, alias);
            inst
        })
        .collect()
}

fn remap_block(block: Block, alias: &HashMap<u32, ValueId>) -> Block {
    Block {
        body: remap_body(block.body, alias),
        result: remap_id(block.result, alias),
    }
}

fn remap_op(op: Op, alias: &HashMap<u32, ValueId>) -> Op {
    let r = |id: ValueId| remap_id(id, alias);
    match op {
        Op::Unary(u, a) => Op::Unary(u, r(a)),
        Op::Binary(b, a, c) => Op::Binary(b, r(a), r(c)),
        Op::Intrinsic(k, args) => Op::Intrinsic(k, args.into_iter().map(r).collect()),
        Op::Construct(args) => Op::Construct(args.into_iter().map(r).collect()),
        Op::Extract(a, i) => Op::Extract(r(a), i),
        Op::Subscript(a, i) => Op::Subscript(r(a), r(i)),
        Op::At(p, a) => Op::At(p, r(a)),
        Op::AtLinear(p, a) => Op::AtLinear(p, r(a)),
        Op::AtFiltered {
            input,
            at,
            repeat,
            lod,
            grad,
        } => Op::AtFiltered {
            input,
            at: r(at),
            repeat,
            lod: lod.map(r),
            grad: grad.map(|(x, y)| (r(x), r(y))),
        },
        Op::Part { input, at, path } => Op::Part {
            input,
            at: at.map(r),
            path: path
                .into_iter()
                .map(|step| match step {
                    Step::Field(f) => Step::Field(f),
                    Step::Index(i) => Step::Index(r(i)),
                })
                .collect(),
        },
        Op::Put(p, a, v) => Op::Put(p, r(a), r(v)),
        Op::Emit(v) => Op::Emit(r(v)),
        Op::Spend(v) => Op::Spend(r(v)),
        Op::Meet(v) => Op::Meet(v.map(r)),
        Op::Call(f, args) => Op::Call(f, args.into_iter().map(r).collect()),
        Op::Key(k) => Op::Key(r(k)),
        Op::Typed(k) => Op::Typed(r(k)),
        Op::Button(b) => Op::Button(r(b)),
        Op::Stick(s) => Op::Stick(r(s)),
        Op::Exchange(a, b) => Op::Exchange(r(a), r(b)),
        Op::If {
            condition,
            then,
            otherwise,
        } => Op::If {
            condition: r(condition),
            then: remap_block(then, alias),
            otherwise: remap_block(otherwise, alias),
        },
        Op::Match {
            scrutinee,
            arms,
            otherwise,
        } => Op::Match {
            scrutinee: r(scrutinee),
            arms: arms
                .into_iter()
                .map(|(vals, b)| (vals, remap_block(b, alias)))
                .collect(),
            otherwise: remap_block(otherwise, alias),
        },
        Op::Loop {
            count,
            bound,
            init,
            until,
            body,
        } => Op::Loop {
            count,
            bound: bound.map(r),
            init: r(init),
            until: until.map(|b| remap_block(b, alias)),
            body: remap_block(body, alias),
        },
        Op::Each { count, body } => Op::Each {
            count,
            body: remap_block(body, alias),
        },
        Op::Lanes { body } => Op::Lanes {
            body: remap_block(body, alias),
        },
        op @ (Op::Const(_)
        | Op::Param(_)
        | Op::Arg(_)
        | Op::Carried
        | Op::Index
        | Op::Coord
        | Op::Domain
        | Op::Time
        | Op::Clock
        | Op::Rate
        | Op::Queued
        | Op::Pointer
        | Op::PointerDown
        | Op::Wheel
        | Op::Pads
        | Op::Window
        | Op::Scale
        | Op::Element
        | Op::Lane
        | Op::Sample(_)
        | Op::Count(_)
        | Op::Size(_)
        | Op::Look) => op,
    }
}

/// Returns a bitmask of `Int`/`Bool` Kernel parameter indices (`0..64`) in
/// `module.manifest.params` that directly or transitively drive an `Op::If`
/// condition or `Op::Match` scrutinee anywhere in the module.
pub fn selector_param_mask(module: &crate::Module) -> u64 {
    fn walk_params(
        body: &[Instruction],
        branch_masks: &[u64],
        deps: &mut HashMap<u32, u64>,
        mask: &mut u64,
    ) {
        for inst in body {
            let dep = match &inst.op {
                Op::Param(p) if *p < 64 && matches!(inst.ty, Type::Int | Type::Bool) => 1u64 << *p,
                Op::Unary(_, a) => deps.get(&a.0).copied().unwrap_or(0),
                Op::Binary(_, a, b) => {
                    deps.get(&a.0).copied().unwrap_or(0) | deps.get(&b.0).copied().unwrap_or(0)
                }
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    let cdep = deps.get(&condition.0).copied().unwrap_or(0);
                    *mask |= cdep;
                    walk_params(&then.body, branch_masks, deps, mask);
                    walk_params(&otherwise.body, branch_masks, deps, mask);
                    if matches!(inst.ty, Type::Int | Type::Bool) {
                        cdep | deps.get(&then.result.0).copied().unwrap_or(0)
                            | deps.get(&otherwise.result.0).copied().unwrap_or(0)
                    } else {
                        0
                    }
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    let sdep = deps.get(&scrutinee.0).copied().unwrap_or(0);
                    *mask |= sdep;
                    let mut out_dep = sdep;
                    for (_, arm) in arms {
                        walk_params(&arm.body, branch_masks, deps, mask);
                        out_dep |= deps.get(&arm.result.0).copied().unwrap_or(0);
                    }
                    walk_params(&otherwise.body, branch_masks, deps, mask);
                    out_dep |= deps.get(&otherwise.result.0).copied().unwrap_or(0);
                    if matches!(inst.ty, Type::Int | Type::Bool) {
                        out_dep
                    } else {
                        0
                    }
                }
                Op::Call(callee, args) => {
                    let sub_mask = branch_masks.get(*callee as usize).copied().unwrap_or(0);
                    if sub_mask != 0 {
                        for (slot, arg) in args.iter().enumerate() {
                            if slot < 64 && (sub_mask & (1u64 << slot)) != 0 {
                                *mask |= deps.get(&arg.0).copied().unwrap_or(0);
                            }
                        }
                    }
                    0
                }
                op => {
                    op.for_each_block(|block| walk_params(&block.body, branch_masks, deps, mask));
                    0
                }
            };
            if dep != 0 {
                deps.insert(inst.id.0, dep);
            }
        }
    }

    if module
        .manifest
        .params
        .iter()
        .all(|p| !matches!(p.ty, Type::Int | Type::Bool))
    {
        return 0;
    }
    let mut branch_masks = Vec::with_capacity(module.functions.len());
    for function in &module.functions {
        let mask = compute_branch_arg_mask(function, &branch_masks);
        branch_masks.push(mask);
    }
    let mut param_mask = 0u64;
    for function in module
        .functions
        .iter()
        .chain(std::iter::once(&module.entry))
        .chain(&module.merge)
        .chain(&module.init)
    {
        let mut deps = HashMap::new();
        walk_params(&function.body, &branch_masks, &mut deps, &mut param_mask);
    }
    param_mask
}

/// Specializes `module` by replacing each fixed `Int`/`Bool` selector parameter
/// in `fixed` with its constant literal and re-running the IR optimizer so dead
/// branches and unreachable helpers fold away.
///
/// The returned module keeps `module.manifest` verbatim so node bindings,
/// uniform layouts, and diagnostics remain unchanged. Returns `None` when none
/// of `fixed` drives a branch in `module`.
pub fn specialize_params(module: &crate::Module, fixed: &[(u32, Value)]) -> Option<crate::Module> {
    fn substitute_body(body: &mut [Instruction], table: &HashMap<u32, Value>) {
        for inst in body {
            if let Op::Param(p) = inst.op
                && let Some(val) = table.get(&p)
            {
                inst.op = Op::Const(val.clone());
            } else {
                inst.op
                    .for_each_block_mut(|block| substitute_body(&mut block.body, table));
            }
        }
    }

    if module.accounted() {
        return None;
    }
    let mask = selector_param_mask(module);
    if mask == 0 {
        return None;
    }
    let mut table = HashMap::new();
    for (idx, val) in fixed {
        if *idx >= 64 || (mask & (1u64 << *idx)) == 0 {
            continue;
        }
        let Some(param) = module.manifest.params.get(*idx as usize) else {
            continue;
        };
        let matches_ty = matches!(
            (param.ty, val),
            (Type::Int, Value::Int(_)) | (Type::Bool, Value::Bool(_))
        );
        if matches_ty {
            table.insert(*idx, val.clone());
        }
    }
    if table.is_empty() {
        return None;
    }
    let mut specialized = module.clone();
    for function in &mut specialized.functions {
        substitute_body(&mut function.body, &table);
    }
    substitute_body(&mut specialized.entry.body, &table);
    if let Some(merge) = &mut specialized.merge {
        substitute_body(&mut merge.body, &table);
    }
    if let Some(init) = &mut specialized.init {
        substitute_body(&mut init.body, &table);
    }
    Some(crate::optimize::optimize(specialized))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BinaryOp, Capability, Field, KernelId, Manifest, Mode, Module, Port, PortType, Scalar,
        Schema, Shape, carried, optimize, validate,
    };

    fn inst(id: u32, ty: Type, op: Op) -> Instruction {
        Instruction {
            id: ValueId(id),
            ty,
            op,
        }
    }

    fn base_structs() -> Vec<StructDef> {
        vec![StructDef {
            name: "Pair".into(),
            fields: vec![
                Field {
                    name: "a".into(),
                    ty: Type::Vec3,
                },
                Field {
                    name: "b".into(),
                    ty: Type::Vec3,
                },
                Field {
                    name: "c".into(),
                    ty: Type::Float,
                },
            ],
            element: None,
        }]
    }

    fn make_module(
        structs: Vec<StructDef>,
        functions: Vec<Function>,
        entry: Function,
        out_ty: Type,
    ) -> Module {
        let out_schema = crate::schema_of(out_ty, &structs).unwrap();
        let manifest = Manifest {
            id: KernelId::new("test.spec", 1).unwrap(),
            mode: Mode::Map,
            requires: [Capability::FieldRead, Capability::FieldWrite]
                .into_iter()
                .collect(),
            inputs: vec![Port {
                name: "x".into(),
                ty: PortType {
                    element: Type::Float,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Float]),
                },
            }],
            outputs: vec![Port {
                name: "out".into(),
                ty: PortType {
                    element: out_ty,
                    shape: Shape::Rows,
                    schema: out_schema,
                },
            }],
            memories: vec![],
            params: vec![],
            budget: crate::DEFAULT_BUDGET,
        };
        let module = Module {
            manifest,
            structs,
            functions,
            entry,
            merge: None,
            init: None,
        };
        validate(module.clone()).expect("test fixture module must be valid");
        module
    }

    /// Builds a helper `dispatch(mode: Int, x: Float) -> Pair` with 4 arms
    /// containing nested struct-returning `If` branches so each arm carries
    /// `Pair` (7 words), plus an outer `Match` carrying `Pair`.
    fn make_dispatcher(name: &str) -> Function {
        // 0: Arg(0) mode: Int
        // 1: Arg(1) x: Float
        // 2: Const(0.0f)
        // 3: Binary(Gt, x, 0.0) -> Bool
        // 4: Match(mode, arms: 0..3, otherwise) -> Pair
        let mut next = 5u32;
        let mut mk_arm = |bias: f32| -> Block {
            let b0 = next;
            let b1 = next + 1;
            let b2 = next + 2;
            let b3 = next + 3;
            let b4 = next + 4;
            let b5 = next + 5;
            let b6 = next + 6;
            let b7 = next + 7;
            let b8 = next + 8;
            next += 9;
            // Inside each arm: an `If` returning `Pair` where all fields vary
            // (so struct narrowing alone cannot eliminate it).
            let if_op = Op::If {
                condition: ValueId(3),
                then: Block {
                    body: vec![
                        inst(b1, Type::Float, Op::Const(Value::Float(bias))),
                        inst(
                            b2,
                            Type::Vec3,
                            Op::Construct(vec![ValueId(1), ValueId(b1), ValueId(2)]),
                        ),
                        inst(
                            b3,
                            Type::Struct(0),
                            Op::Construct(vec![ValueId(b2), ValueId(b2), ValueId(b1)]),
                        ),
                    ],
                    result: ValueId(b3),
                },
                otherwise: Block {
                    body: vec![
                        inst(b4, Type::Float, Op::Const(Value::Float(bias + 1.0))),
                        inst(b5, Type::Float, Op::Const(Value::Float(bias + 2.0))),
                        inst(
                            b6,
                            Type::Vec3,
                            Op::Construct(vec![ValueId(b4), ValueId(1), ValueId(b5)]),
                        ),
                        inst(
                            b7,
                            Type::Vec3,
                            Op::Construct(vec![ValueId(b5), ValueId(b4), ValueId(1)]),
                        ),
                        inst(
                            b8,
                            Type::Struct(0),
                            Op::Construct(vec![ValueId(b6), ValueId(b7), ValueId(1)]),
                        ),
                    ],
                    result: ValueId(b8),
                },
            };
            Block {
                body: vec![inst(b0, Type::Struct(0), if_op)],
                result: ValueId(b0),
            }
        };
        let arm0 = mk_arm(1.0);
        let arm1 = mk_arm(10.0);
        let arm2 = mk_arm(20.0);
        let otherwise = mk_arm(30.0);
        Function {
            name: name.into(),
            args: vec![Type::Int, Type::Float],
            body: vec![
                inst(0, Type::Int, Op::Arg(0)),
                inst(1, Type::Float, Op::Arg(1)),
                inst(2, Type::Float, Op::Const(Value::Float(0.0))),
                inst(
                    3,
                    Type::Bool,
                    Op::Binary(BinaryOp::Greater, ValueId(1), ValueId(2)),
                ),
                inst(
                    4,
                    Type::Struct(0),
                    Op::Match {
                        scrutinee: ValueId(0),
                        arms: vec![(vec![0], arm0), (vec![1], arm1), (vec![2], arm2)],
                        otherwise,
                    },
                ),
            ],
            results: vec![ValueId(4)],
            bindings: vec![],
        }
    }

    #[test]
    fn specializes_constant_selector_dispatcher_and_drops_carried_words() {
        let disp = make_dispatcher("dispatch");
        let entry = Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                inst(0, Type::Float, Op::Sample(0)),
                inst(1, Type::Int, Op::Const(Value::Int(1))),
                inst(
                    2,
                    Type::Struct(0),
                    Op::Call(0, vec![ValueId(1), ValueId(0)]),
                ),
            ],
            results: vec![ValueId(2)],
            bindings: vec![],
        };
        let module = make_module(base_structs(), vec![disp], entry, Type::Struct(0));
        let before_carried = carried(&module).total;
        assert_eq!(before_carried, 35, "outer match (7) + 4 inner ifs (28)");

        let opt = optimize(module);
        validate(opt.clone()).expect("optimized module must validate");
        let after_carried = carried(&opt).total;
        // Only the single taken arm's inner `if` (7 words) remains!
        assert_eq!(
            after_carried, 7,
            "constant selector must fold away match and untaken arms: {after_carried}"
        );
        // Original unspecialized dispatcher is pruned.
        assert!(
            opt.functions.iter().all(|f| f.name != "dispatch"),
            "original unspecialized dispatcher should be pruned"
        );
    }

    #[test]
    fn specializes_transitively_through_thin_wrapper() {
        let leaf = make_dispatcher("leaf");
        let wrapper = Function {
            name: "wrapper".into(),
            args: vec![Type::Int, Type::Float],
            body: vec![
                inst(0, Type::Int, Op::Arg(0)),
                inst(1, Type::Float, Op::Arg(1)),
                inst(
                    2,
                    Type::Struct(0),
                    Op::Call(0, vec![ValueId(0), ValueId(1)]),
                ),
            ],
            results: vec![ValueId(2)],
            bindings: vec![],
        };
        let entry = Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                inst(0, Type::Float, Op::Sample(0)),
                inst(1, Type::Int, Op::Const(Value::Int(2))),
                inst(
                    2,
                    Type::Struct(0),
                    Op::Call(1, vec![ValueId(1), ValueId(0)]),
                ),
            ],
            results: vec![ValueId(2)],
            bindings: vec![],
        };
        let module = make_module(base_structs(), vec![leaf, wrapper], entry, Type::Struct(0));
        let opt = optimize(module);
        validate(opt.clone()).expect("transitively specialized module must validate");
        assert_eq!(
            carried(&opt).total,
            7,
            "wrapper forwarding constant selector must specialize leaf down to 1 arm"
        );
    }

    #[test]
    fn factors_invariant_outer_and_const_struct_fields_out_of_branches() {
        // Pair { a: outer_vec, b: vec3(1.0, 1.0, 1.0), c: varying_float }
        // Only `c` (1 word) varies across the `If` arms; factoring must narrow
        // the `If` to `Float` so zero struct words are carried!
        let entry = Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                inst(0, Type::Float, Op::Sample(0)),
                inst(1, Type::Float, Op::Const(Value::Float(0.0))),
                inst(
                    2,
                    Type::Vec3,
                    Op::Construct(vec![ValueId(0), ValueId(1), ValueId(0)]),
                ),
                inst(
                    3,
                    Type::Bool,
                    Op::Binary(BinaryOp::Greater, ValueId(0), ValueId(1)),
                ),
                inst(
                    4,
                    Type::Struct(0),
                    Op::If {
                        condition: ValueId(3),
                        then: Block {
                            body: vec![
                                inst(5, Type::Float, Op::Const(Value::Float(1.0))),
                                inst(
                                    6,
                                    Type::Vec3,
                                    Op::Construct(vec![ValueId(5), ValueId(5), ValueId(5)]),
                                ),
                                inst(7, Type::Float, Op::Const(Value::Float(2.0))),
                                inst(
                                    8,
                                    Type::Struct(0),
                                    Op::Construct(vec![ValueId(2), ValueId(6), ValueId(7)]),
                                ),
                            ],
                            result: ValueId(8),
                        },
                        otherwise: Block {
                            body: vec![
                                inst(9, Type::Float, Op::Const(Value::Float(1.0))),
                                inst(
                                    10,
                                    Type::Vec3,
                                    Op::Construct(vec![ValueId(9), ValueId(9), ValueId(9)]),
                                ),
                                inst(11, Type::Float, Op::Const(Value::Float(3.0))),
                                inst(
                                    12,
                                    Type::Struct(0),
                                    Op::Construct(vec![ValueId(2), ValueId(10), ValueId(11)]),
                                ),
                            ],
                            result: ValueId(12),
                        },
                    },
                ),
            ],
            results: vec![ValueId(4)],
            bindings: vec![],
        };
        let module = make_module(base_structs(), vec![], entry, Type::Struct(0));
        assert_eq!(carried(&module).total, 7);

        let opt = optimize(module);
        validate(opt.clone()).expect("factored module must validate");
        assert_eq!(
            carried(&opt).total,
            0,
            "factoring invariant outer + const fields must narrow branch to Float (0 carried struct words)"
        );
    }

    #[test]
    fn does_not_conflate_negative_and_positive_zero_when_factoring() {
        // Field `b` has vec3(+0.0, ...) in `then` and vec3(-0.0, ...) in `otherwise`,
        // while field `c` also varies -> 2 varying fields, so factoring MUST NOT fire!
        let entry = Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                inst(0, Type::Float, Op::Sample(0)),
                inst(1, Type::Float, Op::Const(Value::Float(0.0))),
                inst(
                    2,
                    Type::Vec3,
                    Op::Construct(vec![ValueId(0), ValueId(1), ValueId(0)]),
                ),
                inst(
                    3,
                    Type::Bool,
                    Op::Binary(BinaryOp::Greater, ValueId(0), ValueId(1)),
                ),
                inst(
                    4,
                    Type::Struct(0),
                    Op::If {
                        condition: ValueId(3),
                        then: Block {
                            body: vec![
                                inst(5, Type::Float, Op::Const(Value::Float(0.0))),
                                inst(
                                    6,
                                    Type::Vec3,
                                    Op::Construct(vec![ValueId(5), ValueId(5), ValueId(5)]),
                                ),
                                inst(7, Type::Float, Op::Const(Value::Float(2.0))),
                                inst(
                                    8,
                                    Type::Struct(0),
                                    Op::Construct(vec![ValueId(2), ValueId(6), ValueId(7)]),
                                ),
                            ],
                            result: ValueId(8),
                        },
                        otherwise: Block {
                            body: vec![
                                inst(9, Type::Float, Op::Const(Value::Float(-0.0))),
                                inst(
                                    10,
                                    Type::Vec3,
                                    Op::Construct(vec![ValueId(9), ValueId(9), ValueId(9)]),
                                ),
                                inst(11, Type::Float, Op::Const(Value::Float(3.0))),
                                inst(
                                    12,
                                    Type::Struct(0),
                                    Op::Construct(vec![ValueId(2), ValueId(10), ValueId(11)]),
                                ),
                            ],
                            result: ValueId(12),
                        },
                    },
                ),
            ],
            results: vec![ValueId(4)],
            bindings: vec![],
        };
        let module = make_module(base_structs(), vec![], entry, Type::Struct(0));
        let opt = optimize(module);
        validate(opt.clone()).expect("bit-exact module must validate");
        assert_eq!(
            carried(&opt).total,
            7,
            "-0.0 and +0.0 differ in bits and must NOT be treated as identical invariant constants"
        );
    }

    #[test]
    fn pushes_single_field_extract_into_branches_including_nested_uses() {
        // v4 is an unnamed Struct(0)-yielding `If` whose arms vary in ALL fields,
        // and v4 is consumed ONLY via `Op::Extract(v4, 2)` inside a nested `If`!
        let entry = Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                inst(0, Type::Float, Op::Sample(0)),
                inst(1, Type::Float, Op::Const(Value::Float(0.0))),
                inst(
                    2,
                    Type::Bool,
                    Op::Binary(BinaryOp::Greater, ValueId(0), ValueId(1)),
                ),
                inst(3, Type::Float, Op::Const(Value::Float(1.0))),
                inst(
                    4,
                    Type::Bool,
                    Op::Binary(BinaryOp::Greater, ValueId(0), ValueId(3)),
                ),
                inst(
                    5,
                    Type::Struct(0),
                    Op::If {
                        condition: ValueId(2),
                        then: Block {
                            body: vec![
                                inst(
                                    6,
                                    Type::Vec3,
                                    Op::Construct(vec![ValueId(0), ValueId(1), ValueId(3)]),
                                ),
                                inst(
                                    7,
                                    Type::Vec3,
                                    Op::Construct(vec![ValueId(3), ValueId(0), ValueId(1)]),
                                ),
                                inst(
                                    8,
                                    Type::Struct(0),
                                    Op::Construct(vec![ValueId(6), ValueId(7), ValueId(0)]),
                                ),
                            ],
                            result: ValueId(8),
                        },
                        otherwise: Block {
                            body: vec![
                                inst(
                                    9,
                                    Type::Vec3,
                                    Op::Construct(vec![ValueId(1), ValueId(3), ValueId(0)]),
                                ),
                                inst(
                                    10,
                                    Type::Vec3,
                                    Op::Construct(vec![ValueId(0), ValueId(3), ValueId(1)]),
                                ),
                                inst(
                                    11,
                                    Type::Struct(0),
                                    Op::Construct(vec![ValueId(9), ValueId(10), ValueId(3)]),
                                ),
                            ],
                            result: ValueId(11),
                        },
                    },
                ),
                inst(
                    12,
                    Type::Float,
                    Op::If {
                        condition: ValueId(4),
                        then: Block {
                            body: vec![inst(13, Type::Float, Op::Extract(ValueId(5), 2))],
                            result: ValueId(13),
                        },
                        otherwise: Block {
                            body: vec![
                                inst(14, Type::Float, Op::Extract(ValueId(5), 2)),
                                inst(
                                    15,
                                    Type::Float,
                                    Op::Binary(BinaryOp::Add, ValueId(14), ValueId(3)),
                                ),
                            ],
                            result: ValueId(15),
                        },
                    },
                ),
            ],
            results: vec![ValueId(12)],
            bindings: vec![],
        };
        let module = make_module(base_structs(), vec![], entry, Type::Float);
        assert_eq!(carried(&module).total, 7);

        let opt = optimize(module);
        validate(opt.clone()).expect("nested extract-pushdown module must validate");
        assert_eq!(
            carried(&opt).total,
            0,
            "single-field Extract pushdown must narrow struct branch even across nested blocks"
        );
    }

    #[test]
    fn preserves_potentially_failing_arms_in_extract_pushdown() {
        // An arm with integer division (can_fail = true) must NOT allow pushdown
        // to narrow away the struct branch and potentially alter failure checks.
        let structs = vec![StructDef {
            name: "IntPair".into(),
            fields: vec![
                Field {
                    name: "quot".into(),
                    ty: Type::Int,
                },
                Field {
                    name: "keep".into(),
                    ty: Type::Float,
                },
            ],
            element: None,
        }];
        let entry = Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                inst(0, Type::Float, Op::Sample(0)),
                inst(1, Type::Float, Op::Const(Value::Float(0.0))),
                inst(
                    2,
                    Type::Bool,
                    Op::Binary(BinaryOp::Greater, ValueId(0), ValueId(1)),
                ),
                inst(3, Type::Int, Op::Element),
                inst(4, Type::Int, Op::Const(Value::Int(10))),
                inst(
                    5,
                    Type::Struct(0),
                    Op::If {
                        condition: ValueId(2),
                        then: Block {
                            body: vec![
                                inst(
                                    6,
                                    Type::Int,
                                    Op::Binary(BinaryOp::Div, ValueId(4), ValueId(3)),
                                ),
                                inst(
                                    7,
                                    Type::Struct(0),
                                    Op::Construct(vec![ValueId(6), ValueId(0)]),
                                ),
                            ],
                            result: ValueId(7),
                        },
                        otherwise: Block {
                            body: vec![
                                inst(8, Type::Int, Op::Const(Value::Int(1))),
                                inst(
                                    9,
                                    Type::Struct(0),
                                    Op::Construct(vec![ValueId(8), ValueId(1)]),
                                ),
                            ],
                            result: ValueId(9),
                        },
                    },
                ),
                inst(10, Type::Float, Op::Extract(ValueId(5), 1)),
            ],
            results: vec![ValueId(10)],
            bindings: vec![],
        };
        let module = make_module(structs, vec![], entry, Type::Float);
        let opt = optimize(module);
        validate(opt.clone()).expect("fault-preserving module must validate");
        // Verify integer division survived inside the branch!
        let has_div = opt.entry.body.iter().any(|i| {
            i.op.blocks().iter().any(|b| {
                b.body
                    .iter()
                    .any(|bi| matches!(bi.op, Op::Binary(BinaryOp::Div, ..)))
            })
        });
        assert!(
            has_div,
            "potentially failing division in arm must be preserved"
        );
    }

    #[test]
    fn specialize_params_prunes_dead_branches_and_helpers_and_preserves_manifest() {
        // Two heavy-ish branches behind a helper taking `param kind`, called
        // twice from entry (like finite-difference `pbr_normal`).
        let arm_body = |mult: f32| Function {
            name: format!("arm_{mult}"),
            args: vec![Type::Float],
            body: vec![
                inst(0, Type::Float, Op::Arg(0)),
                inst(1, Type::Float, Op::Const(Value::Float(mult))),
                inst(
                    2,
                    Type::Float,
                    Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(1)),
                ),
                inst(3, Type::Float, Op::Const(Value::Float(1.0))),
                inst(
                    4,
                    Type::Float,
                    Op::Binary(BinaryOp::Add, ValueId(2), ValueId(3)),
                ),
            ],
            results: vec![ValueId(4)],
            bindings: vec![],
        };
        let dispatch = Function {
            name: "dispatch".into(),
            args: vec![Type::Float, Type::Int],
            body: vec![
                inst(0, Type::Float, Op::Arg(0)),
                inst(1, Type::Int, Op::Arg(1)),
                inst(2, Type::Int, Op::Const(Value::Int(0))),
                inst(
                    3,
                    Type::Bool,
                    Op::Binary(BinaryOp::Equal, ValueId(1), ValueId(2)),
                ),
                inst(
                    4,
                    Type::Float,
                    Op::If {
                        condition: ValueId(3),
                        then: Block {
                            body: vec![inst(5, Type::Float, Op::Call(0, vec![ValueId(0)]))],
                            result: ValueId(5),
                        },
                        otherwise: Block {
                            body: vec![inst(6, Type::Float, Op::Call(1, vec![ValueId(0)]))],
                            result: ValueId(6),
                        },
                    },
                ),
            ],
            results: vec![ValueId(4)],
            bindings: vec![],
        };
        let entry = Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                inst(0, Type::Float, Op::Sample(0)),
                inst(1, Type::Int, Op::Param(0)),
                inst(2, Type::Float, Op::Call(2, vec![ValueId(0), ValueId(1)])),
                inst(3, Type::Float, Op::Const(Value::Float(0.5))),
                inst(
                    4,
                    Type::Float,
                    Op::Binary(BinaryOp::Add, ValueId(0), ValueId(3)),
                ),
                inst(5, Type::Float, Op::Call(2, vec![ValueId(4), ValueId(1)])),
                inst(
                    6,
                    Type::Float,
                    Op::Binary(BinaryOp::Sub, ValueId(5), ValueId(2)),
                ),
            ],
            results: vec![ValueId(6)],
            bindings: vec![],
        };
        let module = Module {
            manifest: Manifest {
                id: KernelId::new("test.spec_params", 1).unwrap(),
                mode: Mode::Map,
                requires: [Capability::FieldRead, Capability::FieldWrite]
                    .into_iter()
                    .collect(),
                inputs: vec![Port {
                    name: "x".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                outputs: vec![Port {
                    name: "result".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                params: vec![
                    crate::Param {
                        name: "kind".into(),
                        ty: Type::Int,
                        default: Value::Int(0),
                    },
                    crate::Param {
                        name: "unused_int".into(),
                        ty: Type::Int,
                        default: Value::Int(7),
                    },
                ],
                memories: vec![],
                budget: crate::DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![arm_body(2.0), arm_body(5.0), dispatch],
            entry,
            merge: None,
            init: None,
        };
        validate(module.clone()).expect("base module validates");

        assert_eq!(selector_param_mask(&module), 1u64);
        assert!(
            specialize_params(&module, &[(1, Value::Int(9))]).is_none(),
            "non-selector param must not specialize"
        );

        let before_flat = crate::flattened_instructions(&module);
        let spec = specialize_params(&module, &[(0, Value::Int(1))])
            .expect("selector param must specialize");
        validate(spec.clone()).expect("specialized module validates");
        assert_eq!(
            spec.manifest.params, module.manifest.params,
            "manifest params must remain verbatim"
        );
        assert!(
            crate::flattened_instructions(&spec) < before_flat,
            "flattened instructions must shrink after pruning dead branch"
        );
        assert!(
            spec.functions.is_empty(),
            "specialized constant-selector arm should inline and prune dead helpers: {:?}",
            spec.functions.iter().map(|f| &f.name).collect::<Vec<_>>()
        );
    }
}
