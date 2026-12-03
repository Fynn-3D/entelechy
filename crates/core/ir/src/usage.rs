//! Static interprocedural input liveness and vector-lane demand analysis on
//! Entelechy IR.
//!
//! Computes, for every declared input port of a [`Module`], whether its
//! elements, extent metadata, or memory writes contribute to any live output or
//! side effect, whether reads exist that are statically dead (dropped or
//! multiplied by literal zero), and which vector channels (`0..4`) of sampled
//! or addressed elements are actually consumed.

use std::collections::HashMap;

use crate::{
    BinaryOp, Block, Function, Instruction, Intrinsic, Mode, Module, Op, Step, Type, UnaryOp,
    Value, ValueId,
};

/// How a Kernel consumes one of its declared input ports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PortUsage {
    /// At least one element read (`sample`/`at`/`at_linear`/`at_filtered`/`part`
    /// or scatter base) contributes to a live output or side effect.
    pub read: bool,
    /// Extent metadata (`count`/`size`) contributes to a live output or side effect.
    pub metadata: bool,
    /// Written as an ordered memory (`put`).
    pub written: bool,
    /// Bitmask of demanded vector channels (`bit 0 = .x`, `1 = .y`, `2 = .z`,
    /// `3 = .w`) when the input element is a vector (`2..=4` lanes). Zero when
    /// `read` is false or the element is non-vector; all `N` bits set when the
    /// whole vector escapes conservatively.
    pub lanes: u8,
    /// True when the IR contains element reads from this input whose results
    /// never contribute to any live output or side effect (e.g., unused `let`
    /// binding or multiplied by literal `0.0`).
    pub dead_reads: bool,
}

impl PortUsage {
    /// Combines usage observed across multiple call sites, functions, or nodes.
    pub fn merge(&mut self, other: Self) {
        self.read |= other.read;
        self.metadata |= other.metadata;
        self.written |= other.written;
        self.lanes |= other.lanes;
        self.dead_reads |= other.dead_reads;
    }

    /// Whether the input is live in any way (elements, metadata, or writes).
    pub fn is_live(self) -> bool {
        self.read || self.metadata || self.written
    }
}

/// Backward demand propagated to an SSA value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Demand {
    Dead,
    Lanes(u8),
    All,
}

impl Demand {
    fn full(ty: Type) -> Self {
        match ty.lanes() {
            Some((n, _)) if n <= 4 => Self::Lanes((1u8 << n) - 1),
            _ => Self::All,
        }
    }

    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Dead, x) | (x, Self::Dead) => x,
            (Self::All, _) | (_, Self::All) => Self::All,
            (Self::Lanes(a), Self::Lanes(b)) => {
                let m = a | b;
                if m == 0 { Self::Dead } else { Self::Lanes(m) }
            }
        }
    }

    fn is_live(self) -> bool {
        !matches!(self, Self::Dead | Self::Lanes(0))
    }

    fn mask_lanes(self, keep: u8, ty: Type) -> Self {
        if keep == 0 {
            return Self::Dead;
        }
        match self {
            Self::Dead => Self::Dead,
            Self::Lanes(m) => {
                let next = m & keep;
                if next == 0 {
                    Self::Dead
                } else {
                    Self::Lanes(next)
                }
            }
            Self::All => match ty.lanes() {
                Some((n, _)) if n <= 4 => {
                    let next = ((1u8 << n) - 1) & keep;
                    if next == 0 {
                        Self::Dead
                    } else {
                        Self::Lanes(next)
                    }
                }
                _ => Self::All,
            },
        }
    }

    fn to_lane_mask(self, ty: Type) -> u8 {
        let Some((n, _)) = ty.lanes() else {
            return 0;
        };
        if n > 4 {
            return 0;
        }
        let all = (1u8 << n) - 1;
        match self {
            Self::Dead => 0,
            Self::All => all,
            Self::Lanes(m) => m & all,
        }
    }
}

/// Computes static [`PortUsage`] for every declared input of `module`.
pub fn input_usage(module: &Module) -> Vec<PortUsage> {
    let n_inputs = module.manifest.inputs.len();
    let mut usage = vec![PortUsage::default(); n_inputs];
    if n_inputs == 0 {
        return usage;
    }

    // Scatter implicitly copies its `base` input as the output starting point.
    if let Mode::Scatter { base, .. } = module.manifest.mode
        && let Some(port) = module.manifest.inputs.get(base as usize)
    {
        let u = &mut usage[base as usize];
        u.read = true;
        u.lanes |= Demand::full(port.element()).to_lane_mask(port.element());
    }

    // Precompute which helper functions can perform side effects (`Emit`/`Put`/`Spend`/`Meet`).
    let mut fn_side_effects = vec![false; module.functions.len()];
    for (idx, func) in module.functions.iter().enumerate() {
        fn_side_effects[idx] = body_has_side_effect(&func.body, &fn_side_effects);
    }

    let mut analyzer = Analyzer {
        module,
        fn_side_effects: &fn_side_effects,
        memo: HashMap::new(),
    };

    for func in std::iter::once(&module.entry)
        .chain(&module.merge)
        .chain(&module.init)
    {
        let (_, fn_usage) = analyzer.analyze_root(func);
        for (dst, src) in usage.iter_mut().zip(fn_usage) {
            dst.merge(src);
        }
    }

    usage
}

struct Analyzer<'a> {
    module: &'a Module,
    fn_side_effects: &'a [bool],
    memo: HashMap<(u32, Demand), (Vec<Demand>, Vec<PortUsage>)>,
}

impl<'a> Analyzer<'a> {
    fn analyze_root(&mut self, func: &Function) -> (Vec<Demand>, Vec<PortUsage>) {
        let info = FnInfo::collect(func);
        let mut demands = vec![Demand::Dead; info.slots];
        for &res in &func.results {
            if let Some(&ty) = info.types.get(res.0 as usize) {
                demands[res.0 as usize] = demands[res.0 as usize].merge(Demand::full(ty));
            }
        }
        let mut usage = vec![PortUsage::default(); self.module.manifest.inputs.len()];
        let mut arg_demands = vec![Demand::Dead; func.args.len()];
        self.walk_body(
            &func.body,
            &info,
            &mut demands,
            &mut arg_demands,
            &mut usage,
        );
        (arg_demands, usage)
    }

    fn analyze_fn(&mut self, fn_id: u32, ret_demand: Demand) -> (Vec<Demand>, Vec<PortUsage>) {
        if let Some(cached) = self.memo.get(&(fn_id, ret_demand)) {
            return cached.clone();
        }
        let Some(func) = self.module.functions.get(fn_id as usize) else {
            return (
                Vec::new(),
                vec![PortUsage::default(); self.module.manifest.inputs.len()],
            );
        };
        let info = FnInfo::collect(func);
        let mut demands = vec![Demand::Dead; info.slots];
        if ret_demand.is_live() {
            for &res in &func.results {
                if (res.0 as usize) < demands.len() {
                    demands[res.0 as usize] = demands[res.0 as usize].merge(ret_demand);
                }
            }
        }
        let mut usage = vec![PortUsage::default(); self.module.manifest.inputs.len()];
        let mut arg_demands = vec![Demand::Dead; func.args.len()];
        self.walk_body(
            &func.body,
            &info,
            &mut demands,
            &mut arg_demands,
            &mut usage,
        );
        let out = (arg_demands, usage);
        self.memo.insert((fn_id, ret_demand), out.clone());
        out
    }

    fn walk_block(
        &mut self,
        block: &Block,
        block_demand: Demand,
        info: &FnInfo,
        demands: &mut [Demand],
        arg_demands: &mut [Demand],
        usage: &mut [PortUsage],
    ) {
        if block_demand.is_live() && (block.result.0 as usize) < demands.len() {
            let slot = block.result.0 as usize;
            demands[slot] = demands[slot].merge(block_demand);
        }
        self.walk_body(&block.body, info, demands, arg_demands, usage);
    }

    fn walk_body(
        &mut self,
        body: &[Instruction],
        info: &FnInfo,
        demands: &mut [Demand],
        arg_demands: &mut [Demand],
        usage: &mut [PortUsage],
    ) {
        let demand_val = |demands: &mut [Demand], id: ValueId, d: Demand| {
            if d.is_live() && (id.0 as usize) < demands.len() {
                demands[id.0 as usize] = demands[id.0 as usize].merge(d);
            }
        };
        let demand_full = |demands: &mut [Demand], id: ValueId| {
            if let Some(&ty) = info.types.get(id.0 as usize) {
                demand_val(demands, id, Demand::full(ty));
            }
        };

        for inst in body.iter().rev() {
            let mut d = demands
                .get(inst.id.0 as usize)
                .copied()
                .unwrap_or(Demand::Dead);

            // Side-effecting ops are always live roots.
            let is_effect_root = match &inst.op {
                Op::Put(input, addr, val) => {
                    if let Some(u) = usage.get_mut(*input as usize) {
                        u.written = true;
                    }
                    demand_full(demands, *addr);
                    demand_full(demands, *val);
                    true
                }
                Op::Emit(val) | Op::Spend(val) | Op::Meet(Some(val)) => {
                    demand_full(demands, *val);
                    true
                }
                Op::Look | Op::Meet(None) => true,
                Op::Call(fn_id, _)
                    if self
                        .fn_side_effects
                        .get(*fn_id as usize)
                        .copied()
                        .unwrap_or(false) =>
                {
                    true
                }
                _ => false,
            };

            if !d.is_live() && !is_effect_root {
                // Dead instruction: still check nested blocks for side effects,
                // and note any dead input reads.
                match &inst.op {
                    Op::Sample(i)
                    | Op::At(i, _)
                    | Op::AtLinear(i, _)
                    | Op::AtFiltered { input: i, .. }
                    | Op::Part { input: i, .. } => {
                        if let Some(u) = usage.get_mut(*i as usize) {
                            u.dead_reads = true;
                        }
                    }
                    Op::If {
                        condition,
                        then,
                        otherwise,
                    } => {
                        let has_eff = body_has_side_effect(&then.body, self.fn_side_effects)
                            || body_has_side_effect(&otherwise.body, self.fn_side_effects);
                        if has_eff {
                            demand_full(demands, *condition);
                            self.walk_block(then, Demand::Dead, info, demands, arg_demands, usage);
                            self.walk_block(
                                otherwise,
                                Demand::Dead,
                                info,
                                demands,
                                arg_demands,
                                usage,
                            );
                        } else {
                            mark_dead_reads(&then.body, self.module, usage);
                            mark_dead_reads(&otherwise.body, self.module, usage);
                        }
                    }
                    Op::Match {
                        scrutinee,
                        arms,
                        otherwise,
                    } => {
                        let has_eff = body_has_side_effect(&otherwise.body, self.fn_side_effects)
                            || arms
                                .iter()
                                .any(|(_, b)| body_has_side_effect(&b.body, self.fn_side_effects));
                        if has_eff {
                            demand_full(demands, *scrutinee);
                            for (_, arm) in arms {
                                self.walk_block(
                                    arm,
                                    Demand::Dead,
                                    info,
                                    demands,
                                    arg_demands,
                                    usage,
                                );
                            }
                            self.walk_block(
                                otherwise,
                                Demand::Dead,
                                info,
                                demands,
                                arg_demands,
                                usage,
                            );
                        } else {
                            for (_, arm) in arms {
                                mark_dead_reads(&arm.body, self.module, usage);
                            }
                            mark_dead_reads(&otherwise.body, self.module, usage);
                        }
                    }
                    Op::Loop {
                        bound,
                        init,
                        until,
                        body: loop_body,
                        ..
                    } => {
                        let has_eff = body_has_side_effect(&loop_body.body, self.fn_side_effects)
                            || until.as_ref().is_some_and(|u| {
                                body_has_side_effect(&u.body, self.fn_side_effects)
                            });
                        if has_eff {
                            if let Some(b) = bound {
                                demand_full(demands, *b);
                            }
                            demand_full(demands, *init);
                            if let Some(u) = until {
                                self.walk_block(u, Demand::All, info, demands, arg_demands, usage);
                            }
                            self.walk_block(
                                loop_body,
                                Demand::full(inst.ty),
                                info,
                                demands,
                                arg_demands,
                                usage,
                            );
                        } else {
                            if let Some(u) = until {
                                mark_dead_reads(&u.body, self.module, usage);
                            }
                            mark_dead_reads(&loop_body.body, self.module, usage);
                        }
                    }
                    Op::Each {
                        body: each_body, ..
                    }
                    | Op::Lanes { body: each_body } => {
                        if body_has_side_effect(&each_body.body, self.fn_side_effects) {
                            self.walk_block(
                                each_body,
                                Demand::Dead,
                                info,
                                demands,
                                arg_demands,
                                usage,
                            );
                        } else {
                            mark_dead_reads(&each_body.body, self.module, usage);
                        }
                    }
                    Op::Call(fn_id, _) => {
                        if let Some(callee) = self.module.functions.get(*fn_id as usize) {
                            mark_dead_reads(&callee.body, self.module, usage);
                        }
                    }
                    _ => {}
                }
                continue;
            }

            if !d.is_live() {
                d = Demand::Dead;
            }

            match &inst.op {
                Op::Arg(idx) => {
                    if let Some(slot) = arg_demands.get_mut(*idx as usize) {
                        *slot = slot.merge(d);
                    }
                }
                Op::Extract(src, k) => {
                    let src_ty = info.types.get(src.0 as usize).copied();
                    if let Some(ty) = src_ty
                        && ty.lanes().is_some_and(|(n, _)| *k < u32::from(n) && n <= 4)
                    {
                        demand_val(demands, *src, Demand::Lanes(1u8 << *k));
                    } else {
                        demand_full(demands, *src);
                    }
                }
                Op::Construct(parts) => {
                    if let Some((n, _)) = inst.ty.lanes()
                        && n <= 4
                        && let Demand::Lanes(mask) = d
                    {
                        let mut offset = 0u8;
                        let mut all_valid = true;
                        for &part in parts {
                            let Some(&pty) = info.types.get(part.0 as usize) else {
                                all_valid = false;
                                break;
                            };
                            let w = match pty.lanes() {
                                Some((pn, _)) if pn <= 4 => pn,
                                None if pty.words() == Some(1) => 1,
                                _ => {
                                    all_valid = false;
                                    break;
                                }
                            };
                            let sub = (mask >> offset) & ((1u8 << w) - 1);
                            if sub != 0 {
                                let pd = if w == 1 {
                                    Demand::All
                                } else {
                                    Demand::Lanes(sub)
                                };
                                demand_val(demands, part, pd);
                            }
                            offset = offset.saturating_add(w);
                        }
                        if !all_valid {
                            for &part in parts {
                                demand_full(demands, part);
                            }
                        }
                    } else {
                        for &part in parts {
                            demand_full(demands, part);
                        }
                    }
                }
                Op::Unary(UnaryOp::Neg, a) => {
                    demand_val(demands, *a, d);
                }
                Op::Unary(UnaryOp::Not, a) => {
                    demand_full(demands, *a);
                }
                Op::Binary(op, a, b) => {
                    if *op == BinaryOp::Mul {
                        let a_ty = info.types.get(a.0 as usize).copied().unwrap_or(Type::Float);
                        let b_ty = info.types.get(b.0 as usize).copied().unwrap_or(Type::Float);
                        let a_nz = info.nonzero_mask(*a);
                        let b_nz = info.nonzero_mask(*b);
                        let da = if a_ty == inst.ty {
                            d
                        } else {
                            Demand::full(a_ty)
                        };
                        let db = if b_ty == inst.ty {
                            d
                        } else {
                            Demand::full(b_ty)
                        };
                        let da = match b_nz {
                            Some(0) => Demand::Dead,
                            Some(m) if a_ty.lanes().is_some() && b_ty.lanes() == a_ty.lanes() => {
                                da.mask_lanes(m, a_ty)
                            }
                            _ => da,
                        };
                        let db = match a_nz {
                            Some(0) => Demand::Dead,
                            Some(m) if b_ty.lanes().is_some() && a_ty.lanes() == b_ty.lanes() => {
                                db.mask_lanes(m, b_ty)
                            }
                            _ => db,
                        };
                        demand_val(demands, *a, da);
                        demand_val(demands, *b, db);
                    } else if is_componentwise_binary(*op) {
                        let a_ty = info.types.get(a.0 as usize).copied().unwrap_or(Type::Float);
                        let b_ty = info.types.get(b.0 as usize).copied().unwrap_or(Type::Float);
                        let da = if a_ty == inst.ty {
                            d
                        } else {
                            Demand::full(a_ty)
                        };
                        let db = if b_ty == inst.ty {
                            d
                        } else {
                            Demand::full(b_ty)
                        };
                        demand_val(demands, *a, da);
                        demand_val(demands, *b, db);
                    } else {
                        demand_full(demands, *a);
                        demand_full(demands, *b);
                    }
                }
                Op::Intrinsic(intr, args) => {
                    if is_componentwise_intrinsic(*intr) {
                        for &arg in args {
                            let aty = info
                                .types
                                .get(arg.0 as usize)
                                .copied()
                                .unwrap_or(Type::Float);
                            let ad = if aty.lanes() == inst.ty.lanes() && aty.lanes().is_some() {
                                d
                            } else {
                                Demand::full(aty)
                            };
                            demand_val(demands, arg, ad);
                        }
                    } else {
                        for &arg in args {
                            demand_full(demands, arg);
                        }
                    }
                }
                Op::Call(fn_id, args) => {
                    let (callee_args, callee_usage) = self.analyze_fn(*fn_id, d);
                    for (arg, ad) in args.iter().zip(callee_args) {
                        demand_val(demands, *arg, ad);
                    }
                    for (dst, src) in usage.iter_mut().zip(callee_usage) {
                        dst.merge(src);
                    }
                }
                Op::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    demand_full(demands, *condition);
                    self.walk_block(then, d, info, demands, arg_demands, usage);
                    self.walk_block(otherwise, d, info, demands, arg_demands, usage);
                }
                Op::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    demand_full(demands, *scrutinee);
                    for (_, arm) in arms {
                        self.walk_block(arm, d, info, demands, arg_demands, usage);
                    }
                    self.walk_block(otherwise, d, info, demands, arg_demands, usage);
                }
                Op::Loop {
                    bound,
                    init,
                    until,
                    body: loop_body,
                    ..
                } => {
                    if let Some(b) = bound {
                        demand_full(demands, *b);
                    }
                    let carried_demand = Demand::full(inst.ty);
                    demand_val(demands, *init, carried_demand);
                    if let Some(u) = until {
                        self.walk_block(u, Demand::All, info, demands, arg_demands, usage);
                    }
                    self.walk_block(loop_body, carried_demand, info, demands, arg_demands, usage);
                }
                Op::Each {
                    body: each_body, ..
                }
                | Op::Lanes { body: each_body } => {
                    let elem_demand = info
                        .types
                        .get(each_body.result.0 as usize)
                        .copied()
                        .map(Demand::full)
                        .unwrap_or(Demand::All);
                    self.walk_block(each_body, elem_demand, info, demands, arg_demands, usage);
                }
                Op::Sample(i) => {
                    if let Some(u) = usage.get_mut(*i as usize) {
                        u.read = true;
                        u.lanes |= d.to_lane_mask(inst.ty);
                    }
                }
                Op::At(i, addr) | Op::AtLinear(i, addr) => {
                    if let Some(u) = usage.get_mut(*i as usize) {
                        u.read = true;
                        u.lanes |= d.to_lane_mask(inst.ty);
                    }
                    demand_full(demands, *addr);
                }
                Op::AtFiltered {
                    input,
                    at,
                    lod,
                    grad,
                    ..
                } => {
                    if let Some(u) = usage.get_mut(*input as usize) {
                        u.read = true;
                        u.lanes |= d.to_lane_mask(inst.ty);
                    }
                    demand_full(demands, *at);
                    if let Some(l) = lod {
                        demand_full(demands, *l);
                    }
                    if let Some((dx, dy)) = grad {
                        demand_full(demands, *dx);
                        demand_full(demands, *dy);
                    }
                }
                Op::Part { input, at, path } => {
                    if let Some(u) = usage.get_mut(*input as usize) {
                        u.read = true;
                        if let Some(port) = self.module.manifest.inputs.get(*input as usize)
                            && let Some((n, _)) = port.element().lanes()
                            && n <= 4
                        {
                            match path.first() {
                                Some(Step::Field(k)) if *k < u32::from(n) => {
                                    u.lanes |= 1u8 << *k;
                                }
                                _ => {
                                    u.lanes |= (1u8 << n) - 1;
                                }
                            }
                        }
                    }
                    if let Some(a) = at {
                        demand_full(demands, *a);
                    }
                    for step in path {
                        if let Step::Index(idx) = step {
                            demand_full(demands, *idx);
                        }
                    }
                }
                Op::Count(i) | Op::Size(i) => {
                    if let Some(u) = usage.get_mut(*i as usize) {
                        u.metadata = true;
                    }
                }
                Op::Put(..) | Op::Emit(..) | Op::Spend(..) | Op::Look | Op::Meet(..) => {}
                other => {
                    other.for_each_operand(|op_id| demand_full(demands, op_id));
                }
            }
        }
    }
}

struct FnInfo {
    slots: usize,
    types: Vec<Type>,
    /// Non-zero bitmask for compile-time constant scalars/vectors (bit `k` set
    /// when lane `k` is non-zero; `0` means exact literal zero across all lanes).
    const_nonzero: Vec<Option<u8>>,
}

impl FnInfo {
    fn collect(func: &Function) -> Self {
        let mut max_id = 0usize;
        fn find_max(body: &[Instruction], max_id: &mut usize) {
            for inst in body {
                *max_id = (*max_id).max(inst.id.0 as usize + 1);
                inst.op.for_each_block(|b| find_max(&b.body, max_id));
            }
        }
        find_max(&func.body, &mut max_id);
        let mut info = Self {
            slots: max_id,
            types: vec![Type::Float; max_id],
            const_nonzero: vec![None; max_id],
        };
        info.populate(&func.body);
        info
    }

    fn populate(&mut self, body: &[Instruction]) {
        for inst in body {
            let idx = inst.id.0 as usize;
            self.types[idx] = inst.ty;
            self.const_nonzero[idx] = match &inst.op {
                Op::Const(v) => value_nonzero_mask(v),
                Op::Construct(parts) => {
                    construct_nonzero_mask(parts, inst.ty, &self.types, &self.const_nonzero)
                }
                _ => None,
            };
            inst.op.for_each_block(|b| self.populate(&b.body));
        }
    }

    fn nonzero_mask(&self, id: ValueId) -> Option<u8> {
        self.const_nonzero.get(id.0 as usize).copied().flatten()
    }
}

fn value_nonzero_mask(v: &Value) -> Option<u8> {
    match v {
        Value::Float(x) => Some(u8::from(*x != 0.0)),
        Value::Double(x) => Some(u8::from(*x != 0.0)),
        Value::Int(x) => Some(u8::from(*x != 0)),
        Value::Long(x) => Some(u8::from(*x != 0)),
        Value::Vec2(a) => Some(u8::from(a[0] != 0.0) | (u8::from(a[1] != 0.0) << 1)),
        Value::Vec3(a) => Some(
            u8::from(a[0] != 0.0) | (u8::from(a[1] != 0.0) << 1) | (u8::from(a[2] != 0.0) << 2),
        ),
        Value::Vec4(a) => Some(
            u8::from(a[0] != 0.0)
                | (u8::from(a[1] != 0.0) << 1)
                | (u8::from(a[2] != 0.0) << 2)
                | (u8::from(a[3] != 0.0) << 3),
        ),
        Value::IVec2(a) => Some(u8::from(a[0] != 0) | (u8::from(a[1] != 0) << 1)),
        Value::IVec3(a) => {
            Some(u8::from(a[0] != 0) | (u8::from(a[1] != 0) << 1) | (u8::from(a[2] != 0) << 2))
        }
        Value::IVec4(a) => Some(
            u8::from(a[0] != 0)
                | (u8::from(a[1] != 0) << 1)
                | (u8::from(a[2] != 0) << 2)
                | (u8::from(a[3] != 0) << 3),
        ),
        _ => None,
    }
}

fn construct_nonzero_mask(
    parts: &[ValueId],
    ty: Type,
    types: &[Type],
    const_nonzero: &[Option<u8>],
) -> Option<u8> {
    let (n, _) = ty.lanes()?;
    if n > 4 {
        return None;
    }
    let mut mask = 0u8;
    let mut offset = 0u8;
    for &part in parts {
        let pm = const_nonzero.get(part.0 as usize).copied().flatten()?;
        let pty = *types.get(part.0 as usize)?;
        let w = match pty.lanes() {
            Some((pn, _)) if pn <= 4 => pn,
            None if pty.words() == Some(1) => 1,
            _ => return None,
        };
        mask |= (pm & ((1u8 << w) - 1)) << offset;
        offset = offset.saturating_add(w);
    }
    Some(mask)
}

fn is_componentwise_binary(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add
            | BinaryOp::Sub
            | BinaryOp::Mul
            | BinaryOp::Div
            | BinaryOp::Rem
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
            | BinaryOp::Shr
            | BinaryOp::Ushr
    )
}

fn is_componentwise_intrinsic(intr: Intrinsic) -> bool {
    matches!(
        intr,
        Intrinsic::Floor
            | Intrinsic::Ceil
            | Intrinsic::Round
            | Intrinsic::Sign
            | Intrinsic::Log
            | Intrinsic::Tan
            | Intrinsic::Asin
            | Intrinsic::Acos
            | Intrinsic::Atan
            | Intrinsic::Fract
            | Intrinsic::Abs
            | Intrinsic::Sqrt
            | Intrinsic::Sin
            | Intrinsic::Cos
            | Intrinsic::Min
            | Intrinsic::Max
            | Intrinsic::Clamp
            | Intrinsic::Mix
            | Intrinsic::Pow
            | Intrinsic::Exp
            | Intrinsic::Step
            | Intrinsic::Smoothstep
            | Intrinsic::Trunc
            | Intrinsic::Exp2
            | Intrinsic::Log2
            | Intrinsic::Sinh
            | Intrinsic::Cosh
            | Intrinsic::Tanh
            | Intrinsic::Fma
            | Intrinsic::ToFloat
            | Intrinsic::ToInt
            | Intrinsic::ToDouble
            | Intrinsic::ToLong
    )
}

fn body_has_side_effect(body: &[Instruction], fn_side_effects: &[bool]) -> bool {
    body.iter().any(|inst| match &inst.op {
        Op::Put(..) | Op::Emit(..) | Op::Spend(..) | Op::Look | Op::Meet(..) => true,
        Op::Call(fn_id, _) => fn_side_effects
            .get(*fn_id as usize)
            .copied()
            .unwrap_or(false),
        other => other.any_block(|b| body_has_side_effect(&b.body, fn_side_effects)),
    })
}

fn mark_dead_reads(body: &[Instruction], module: &Module, usage: &mut [PortUsage]) {
    for inst in body {
        match &inst.op {
            Op::Sample(i)
            | Op::At(i, _)
            | Op::AtLinear(i, _)
            | Op::AtFiltered { input: i, .. }
            | Op::Part { input: i, .. } => {
                if let Some(u) = usage.get_mut(*i as usize) {
                    u.dead_reads = true;
                }
            }
            Op::Call(fn_id, _) => {
                if let Some(callee) = module.functions.get(*fn_id as usize) {
                    mark_dead_reads(&callee.body, module, usage);
                }
            }
            other => other.for_each_block(|b| mark_dead_reads(&b.body, module, usage)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Capabilities, Capability, KernelId, Manifest, Port, PortType, Schema, Shape};

    fn port(name: &str, ty: Type) -> Port {
        let scalars = vec![crate::scalar_kind(ty).unwrap(); ty.words().unwrap()];
        Port {
            name: name.to_owned(),
            ty: PortType {
                shape: Shape::Grid,
                element: ty,
                schema: Schema::new(scalars),
            },
        }
    }

    fn base_module(inputs: Vec<Port>, functions: Vec<Function>, entry: Function) -> Module {
        Module {
            manifest: Manifest {
                id: KernelId::new("test.u", 1).unwrap(),
                mode: Mode::Map,
                requires: Capabilities::from_iter([Capability::FieldRead, Capability::FieldWrite]),
                inputs,
                params: vec![],
                outputs: vec![port("out", Type::Vec4)],
                memories: vec![],
                budget: crate::DEFAULT_BUDGET,
            },
            structs: vec![],
            functions,
            entry,
            merge: None,
            init: None,
        }
    }

    #[test]
    fn tracks_single_channel_xy_normal_dead_zero_mul_and_interprocedural_calls() {
        // Helper: `fn unpack_xy(v: Vec4) -> Vec2 { let n = v * 2.0 - 1.0; return vec2(n.x, n.y); }`
        let helper = Function {
            name: "unpack_xy".to_owned(),
            args: vec![Type::Vec4],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Vec4,
                    op: Op::Arg(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(2.0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Vec4,
                    op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Vec4,
                    op: Op::Binary(BinaryOp::Sub, ValueId(2), ValueId(3)),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(4), 0),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(4), 1),
                },
                Instruction {
                    id: ValueId(7),
                    ty: Type::Vec2,
                    op: Op::Construct(vec![ValueId(5), ValueId(6)]),
                },
            ],
            results: vec![ValueId(7)],
            bindings: vec![],
        };

        // Entry reads:
        // - input 0 (normal): passed to `unpack_xy` -> only lanes x,y (0b0011)
        // - input 1 (sss): sampled and `.z` extracted -> only lane z (0b0100)
        // - input 2 (albedo_dead): sampled and multiplied by 0.0 -> dead_reads=true, read=false
        // - input 3 (never_used): untouched -> read=false, dead_reads=false
        let entry = Function {
            name: "compute".to_owned(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Vec4,
                    op: Op::Sample(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Vec2,
                    op: Op::Call(0, vec![ValueId(0)]),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(1), 0),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(1), 1),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Vec4,
                    op: Op::Sample(1),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(4), 2),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Vec4,
                    op: Op::Sample(2),
                },
                Instruction {
                    id: ValueId(7),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.0)),
                },
                Instruction {
                    id: ValueId(8),
                    ty: Type::Vec4,
                    op: Op::Binary(BinaryOp::Mul, ValueId(6), ValueId(7)),
                },
                Instruction {
                    id: ValueId(9),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(8), 0),
                },
                Instruction {
                    id: ValueId(10),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Add, ValueId(2), ValueId(9)),
                },
                Instruction {
                    id: ValueId(11),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(12),
                    ty: Type::Vec4,
                    op: Op::Construct(vec![ValueId(10), ValueId(3), ValueId(5), ValueId(11)]),
                },
            ],
            results: vec![ValueId(12)],
            bindings: vec![],
        };

        let module = base_module(
            vec![
                port("normal", Type::Vec4),
                port("sss", Type::Vec4),
                port("albedo_dead", Type::Vec4),
                port("never_used", Type::Vec4),
            ],
            vec![helper],
            entry,
        );
        let usage = input_usage(&module);
        assert_eq!(usage.len(), 4);
        assert!(usage[0].read && usage[0].lanes == 0b0011 && !usage[0].dead_reads);
        assert!(usage[1].read && usage[1].lanes == 0b0100 && !usage[1].dead_reads);
        assert!(!usage[2].read && usage[2].lanes == 0 && usage[2].dead_reads);
        assert!(!usage[3].read && !usage[3].metadata && !usage[3].dead_reads);
    }
}
