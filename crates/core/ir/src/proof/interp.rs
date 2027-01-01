//! Path-sensitive interval abstract interpreter over Entelechy IR.

use std::collections::{BTreeSet, HashMap};

use crate::{
    BinaryOp, Block, Encoding, Function, Instruction, Intrinsic, Module, Op, Shape, StructDef,
    Type, UnaryOp, Value, ValueId,
};

use super::additive::{apply_additive_bounds, extract_additive_loop_bounds, intervals_equal};
use super::contract::{
    FnContractSpec, apply_verified_ensures_to_result, apply_verified_requires_to_args,
};
use super::interval::{AbsBool, AbsScalar, AbsVal, Interval};
use super::octagon::{OctVar, Octagon};
use super::{FunctionSafety, ProofAssumptions, SafetyFacts};

/// Which function inside [`Module`] is currently executing so per-function
/// `ValueId`s never collide in [`SafetyFacts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum FnScope {
    Entry,
    Merge,
    Init,
    Helper(usize),
}

#[derive(Default)]
struct ScopeSafety {
    safe_div: BTreeSet<ValueId>,
    unsafe_div: BTreeSet<ValueId>,
    safe_sub: BTreeSet<ValueId>,
    unsafe_sub: BTreeSet<ValueId>,
    safe_at: BTreeSet<ValueId>,
    unsafe_at: BTreeSet<ValueId>,
    safe_ovf: BTreeSet<ValueId>,
    unsafe_ovf: BTreeSet<ValueId>,
}

impl ScopeSafety {
    fn finish(self) -> FunctionSafety {
        FunctionSafety {
            safe_div_rem: self
                .safe_div
                .difference(&self.unsafe_div)
                .copied()
                .collect(),
            in_bounds_subscript: self
                .safe_sub
                .difference(&self.unsafe_sub)
                .copied()
                .collect(),
            in_bounds_rows_at: self.safe_at.difference(&self.unsafe_at).copied().collect(),
            no_overflow_int: self
                .safe_ovf
                .difference(&self.unsafe_ovf)
                .copied()
                .collect(),
        }
    }
}

/// Interprocedural relational context propagated across `Op::Call` into a
/// callee's fresh [`Octagon`] (and included in [`FnSummaryEntry`] cache keys).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct CallRelContext {
    /// Pairwise integer differences `arg[a] - arg[b] <= c` proved at the call site.
    pub(super) arg_diffs: Vec<(usize, usize, i64)>,
    /// Input count bounds `arg[k] < count(input)` proved at the call site.
    pub(super) arg_lt_count: Vec<(usize, u32)>,
}

struct FnSummaryEntry {
    args: Vec<AbsVal>,
    rel: CallRelContext,
    results: Vec<AbsVal>,
}

struct WidenedSummaryEntry {
    args: Vec<AbsVal>,
    results: Vec<AbsVal>,
    steps: u8,
}

const MAX_SUMMARIES_PER_FN: usize = 16;
const MAX_TOTAL_CALL_EVALS: usize = 1024;

/// One observed `Op::Call` site with path-sensitive argument intervals and
/// caller-proved relational constraints, used by compile-time contract checks.
#[derive(Clone, Debug)]
pub(super) struct ObservedCall {
    pub(super) caller: FnScope,
    pub(super) call_site: ValueId,
    pub(super) callee: usize,
    pub(super) args: Vec<AbsVal>,
    pub(super) rel: CallRelContext,
}

pub(super) struct IntervalInterp<'a> {
    pub(super) module: &'a Module,
    pub(super) assumptions: &'a ProofAssumptions,
    pub(super) div_sites_checked: usize,
    pub(super) div_zero_risks: Vec<String>,
    pub(super) domain_faults: Vec<String>,
    pub(super) fn_summary_hits: usize,
    /// When true (used by [`derive_safety_facts`]), integer arithmetic that
    /// could overflow signed machine bounds widens to the full machine range
    /// instead of assuming non-failing execution, because JIT/Wasm/WGSL
    /// record `OVERFLOW` in error flags and continue executing with wrapped
    /// values.
    strict_wrapping: bool,
    record_calls: bool,
    observed_calls: Vec<ObservedCall>,
    unroll_budget: usize,
    loop_fixpoint_budget: usize,
    total_call_evals: usize,
    scope: FnScope,
    loop_depth: usize,
    safety: HashMap<FnScope, ScopeSafety>,
    summaries: HashMap<usize, Vec<FnSummaryEntry>>,
    widened_summaries: HashMap<usize, WidenedSummaryEntry>,
    verified_contracts: HashMap<usize, Vec<FnContractSpec>>,
}

impl<'a> IntervalInterp<'a> {
    pub(super) fn new(module: &'a Module, assumptions: &'a ProofAssumptions) -> Self {
        Self {
            module,
            assumptions,
            div_sites_checked: 0,
            div_zero_risks: Vec::new(),
            domain_faults: Vec::new(),
            fn_summary_hits: 0,
            strict_wrapping: false,
            record_calls: false,
            observed_calls: Vec::new(),
            unroll_budget: 2048,
            loop_fixpoint_budget: 512,
            total_call_evals: 0,
            scope: FnScope::Entry,
            loop_depth: 0,
            safety: HashMap::new(),
            summaries: HashMap::new(),
            widened_summaries: HashMap::new(),
            verified_contracts: HashMap::new(),
        }
    }

    pub(super) fn with_strict_wrapping(mut self) -> Self {
        self.strict_wrapping = true;
        self
    }

    pub(super) fn with_record_calls(mut self) -> Self {
        self.record_calls = true;
        self
    }

    pub(super) fn with_verified_contracts(mut self, specs: &[FnContractSpec]) -> Self {
        for spec in specs {
            self.verified_contracts
                .entry(spec.fn_index)
                .or_default()
                .push(spec.clone());
        }
        self
    }

    pub(super) fn take_observed_calls(&mut self) -> Vec<ObservedCall> {
        std::mem::take(&mut self.observed_calls)
    }

    pub(super) fn into_safety_facts(mut self) -> SafetyFacts {
        let entry = self
            .safety
            .remove(&FnScope::Entry)
            .map(ScopeSafety::finish)
            .unwrap_or_default();
        let merge = self
            .safety
            .remove(&FnScope::Merge)
            .map(ScopeSafety::finish)
            .unwrap_or_default();
        let init = self
            .safety
            .remove(&FnScope::Init)
            .map(ScopeSafety::finish)
            .unwrap_or_default();
        let functions = (0..self.module.functions.len())
            .map(|i| {
                self.safety
                    .remove(&FnScope::Helper(i))
                    .map(ScopeSafety::finish)
                    .unwrap_or_default()
            })
            .collect();
        SafetyFacts {
            entry,
            merge,
            init,
            functions,
        }
    }

    fn record_div_safety(&mut self, id: ValueId, safe: bool) {
        let entry = self.safety.entry(self.scope).or_default();
        if safe {
            entry.safe_div.insert(id);
        } else {
            entry.unsafe_div.insert(id);
        }
    }

    fn record_subscript_safety(&mut self, id: ValueId, safe: bool) {
        let entry = self.safety.entry(self.scope).or_default();
        if safe {
            entry.safe_sub.insert(id);
        } else {
            entry.unsafe_sub.insert(id);
        }
    }

    fn record_rows_at_safety(&mut self, id: ValueId, safe: bool) {
        let entry = self.safety.entry(self.scope).or_default();
        if safe {
            entry.safe_at.insert(id);
        } else {
            entry.unsafe_at.insert(id);
        }
    }

    fn record_overflow_safety(&mut self, id: ValueId, safe: bool) {
        let entry = self.safety.entry(self.scope).or_default();
        if safe {
            entry.safe_ovf.insert(id);
        } else {
            entry.unsafe_ovf.insert(id);
        }
    }

    pub(super) fn abstract_of_type(&self, ty: Type, base_interval: Interval) -> AbsVal {
        match ty {
            Type::Bool => AbsVal::Bool(AbsBool::Unknown),
            Type::Int => AbsVal::scalar(base_interval.clamp_i32()),
            Type::Long => AbsVal::scalar(base_interval.clamp_i64()),
            Type::Float | Type::Double => AbsVal::scalar(base_interval),
            Type::Vector(s, n) => {
                let elem = self.abstract_of_type(Type::Scalar(s), base_interval);
                AbsVal::Aggregate(vec![elem; usize::from(n)])
            }
            Type::Matrix(s, n) => {
                let col = self.abstract_of_type(Type::Vector(s, n), base_interval);
                AbsVal::Aggregate(vec![col; usize::from(n)])
            }
            Type::Struct(idx) => {
                if let Some(def) = self.module.structs.get(idx as usize) {
                    AbsVal::Aggregate(
                        def.fields
                            .iter()
                            .map(|f| self.abstract_of_type(f.ty, base_interval))
                            .collect(),
                    )
                } else {
                    AbsVal::scalar(Interval::top())
                }
            }
        }
    }

    fn encoding_interval(enc: Encoding, ty: Type, strict_wrapping: bool) -> Interval {
        match enc {
            Encoding::Unorm8 | Encoding::Unorm16 => Interval::range(0.0, 1.0),
            Encoding::Snorm8 => Interval::range(-1.0, 1.0),
            Encoding::U8 => Interval::range(0.0, 255.0),
            Encoding::I8 => Interval::range(-128.0, 127.0),
            Encoding::U16 => Interval::range(0.0, 65535.0),
            Encoding::I16 => Interval::range(-32768.0, 32767.0),
            // Half-precision storage preserves NaN and ±Inf (host/encoding.rs).
            Encoding::F16 => Interval {
                lo: -65504.0,
                hi: 65504.0,
                may_be_nan: true,
                may_be_inf: true,
            },
            Encoding::Word if ty == Type::Int => Interval::i32_range(),
            Encoding::Word if ty == Type::Long => Interval::i64_range(),
            Encoding::Word if strict_wrapping => Interval::top(),
            Encoding::Word => Interval::any_finite(),
        }
    }

    pub(super) fn unconstrained_for_type(&self, ty: Type) -> AbsVal {
        self.build_named_abs(ty, "", &mut |_, leaf_ty| match leaf_ty {
            Type::Int => Interval::i32_range(),
            Type::Long => Interval::i64_range(),
            _ if self.strict_wrapping => Interval::top(),
            _ => Interval::any_finite(),
        })
    }

    pub(super) fn input_abs(&self, input_idx: u32) -> AbsVal {
        let Some(port) = self.module.manifest.inputs.get(input_idx as usize) else {
            return AbsVal::scalar(Interval::top());
        };
        let encodings = port.ty.schema.encodings();
        let mut cursor = 0usize;
        let strict = self.strict_wrapping;
        self.build_named_abs(port.ty.element, &port.name, &mut |full_name, leaf_ty| {
            let enc = encodings.get(cursor).copied().unwrap_or(Encoding::Word);
            cursor += 1;
            if let Some(&(lo, hi)) = self
                .assumptions
                .ranges
                .get(full_name)
                .or_else(|| self.assumptions.ranges.get(&port.name))
            {
                Interval::range(lo, hi)
            } else {
                Self::encoding_interval(enc, leaf_ty, strict)
            }
        })
    }

    pub(super) fn param_abs(&self, param_idx: u32) -> AbsVal {
        let Some(param) = self.module.manifest.params.get(param_idx as usize) else {
            return AbsVal::scalar(Interval::top());
        };
        let strict = self.strict_wrapping;
        self.build_named_abs(param.ty, &param.name, &mut |full_name, leaf_ty| {
            if let Some(&(lo, hi)) = self
                .assumptions
                .ranges
                .get(full_name)
                .or_else(|| self.assumptions.ranges.get(&param.name))
            {
                Interval::range(lo, hi)
            } else if leaf_ty == Type::Int {
                Interval::i32_range()
            } else if leaf_ty == Type::Long {
                Interval::i64_range()
            } else if strict {
                Interval::top()
            } else {
                Interval::any_finite()
            }
        })
    }

    fn build_named_abs(
        &self,
        ty: Type,
        prefix: &str,
        leaf: &mut impl FnMut(&str, Type) -> Interval,
    ) -> AbsVal {
        match ty {
            Type::Bool => AbsVal::Bool(AbsBool::Unknown),
            Type::Float | Type::Double | Type::Int | Type::Long => AbsVal::scalar(leaf(prefix, ty)),
            Type::Vector(s, n) => {
                let lanes = ["x", "y", "z", "w"];
                let mut parts = Vec::with_capacity(usize::from(n));
                for &lane in lanes.iter().take(usize::from(n)) {
                    let sub = format!("{prefix}.{lane}");
                    parts.push(self.build_named_abs(Type::Scalar(s), &sub, leaf));
                }
                AbsVal::Aggregate(parts)
            }
            Type::Matrix(s, n) => {
                let mut cols = Vec::with_capacity(usize::from(n));
                for c in 0..usize::from(n) {
                    let sub = format!("{prefix}.{c}");
                    cols.push(self.build_named_abs(Type::Vector(s, n), &sub, leaf));
                }
                AbsVal::Aggregate(cols)
            }
            Type::Struct(idx) => {
                if let Some(def) = self.module.structs.get(idx as usize) {
                    let mut parts = Vec::with_capacity(def.fields.len());
                    for field in &def.fields {
                        let sub = format!("{prefix}.{}", field.name);
                        parts.push(self.build_named_abs(field.ty, &sub, leaf));
                    }
                    AbsVal::Aggregate(parts)
                } else {
                    AbsVal::scalar(Interval::top())
                }
            }
        }
    }

    pub(super) fn abs_const(val: &Value) -> AbsVal {
        match val {
            Value::Float(v) => AbsVal::scalar(Interval::point(f64::from(*v))),
            Value::Double(v) => AbsVal::scalar(Interval::point(*v)),
            Value::Int(v) => AbsVal::scalar(Interval::point(f64::from(*v))),
            Value::Long(v) => AbsVal::scalar(Interval::point(*v as f64)),
            Value::Bool(b) => AbsVal::Bool(if *b {
                AbsBool::AlwaysTrue
            } else {
                AbsBool::AlwaysFalse
            }),
            Value::Vec2(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::Vec3(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::Vec4(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::IVec2(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::IVec3(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::IVec4(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::Record(fields) => {
                AbsVal::Aggregate(fields.iter().map(Self::abs_const).collect())
            }
            _ => AbsVal::scalar(Interval::any_finite()),
        }
    }

    pub(super) fn eval_function(&mut self, func: &Function, args: &[AbsVal]) -> Vec<AbsVal> {
        self.eval_function_in(FnScope::Entry, func, args, &CallRelContext::default())
    }

    pub(super) fn eval_function_in(
        &mut self,
        scope: FnScope,
        func: &Function,
        args: &[AbsVal],
        rel: &CallRelContext,
    ) -> Vec<AbsVal> {
        self.eval_function_detailed(scope, func, args, rel).0
    }

    pub(super) fn eval_function_detailed(
        &mut self,
        scope: FnScope,
        func: &Function,
        args: &[AbsVal],
        rel: &CallRelContext,
    ) -> (Vec<AbsVal>, HashMap<usize, ValueId>, Octagon) {
        let prev_scope = self.scope;
        let prev_loop_depth = self.loop_depth;
        self.scope = scope;
        self.loop_depth = 0;

        let mut env: HashMap<ValueId, AbsVal> = HashMap::new();
        let mut ops: HashMap<ValueId, Op> = HashMap::new();
        let mut types: HashMap<ValueId, Type> = HashMap::new();
        let mut oct = Octagon::new();
        let mut arg_ids: HashMap<usize, ValueId> = HashMap::new();

        // Pre-seed integer input counts in [0, i32::MAX].
        for i in 0..self.module.manifest.inputs.len() {
            oct.add_ge(OctVar::Count(i as u32), 0);
            oct.add_le(OctVar::Count(i as u32), i64::from(i32::MAX));
        }

        // When executing a helper function that has statically verified
        // `requires` contracts, tighten its incoming arguments and relational
        // context with those preconditions so even widened summaries retain
        // contract-proved bounds for check elision.
        let mut effective_args: Vec<AbsVal> = args.to_vec();
        let mut effective_rel = rel.clone();
        if let FnScope::Helper(fn_idx) = scope
            && let Some(specs) = self.verified_contracts.get(&fn_idx)
        {
            for spec in specs {
                apply_verified_requires_to_args(
                    func,
                    spec,
                    &mut effective_args,
                    &mut effective_rel,
                );
            }
        }
        let args = effective_args.as_slice();
        let rel = &effective_rel;

        // Pre-scan `Op::Arg` definitions so interprocedural relational facts and
        // caller-proved bounds can be attached before any instruction runs.
        for inst in &func.body {
            if let Op::Arg(k) = inst.op {
                arg_ids.insert(k as usize, inst.id);
                if inst.ty == Type::Int
                    && let Some(av) = args.get(k as usize)
                {
                    let iv = av.as_interval();
                    if iv.is_finite() {
                        if iv.lo >= f64::from(i32::MIN) && iv.lo <= f64::from(i32::MAX) {
                            oct.add_ge(OctVar::Value(inst.id), iv.lo.ceil() as i64);
                        }
                        if iv.hi >= f64::from(i32::MIN) && iv.hi <= f64::from(i32::MAX) {
                            oct.add_le(OctVar::Value(inst.id), iv.hi.floor() as i64);
                        }
                    }
                }
            }
        }
        for &(a, b, diff) in &rel.arg_diffs {
            if let (Some(&va), Some(&vb)) = (arg_ids.get(&a), arg_ids.get(&b)) {
                oct.add_diff_le(OctVar::Value(va), OctVar::Value(vb), diff);
            }
        }
        for &(k, inp) in &rel.arg_lt_count {
            if let Some(&vk) = arg_ids.get(&k) {
                oct.add_diff_le(OctVar::Value(vk), OctVar::Count(inp), -1);
            }
        }

        self.eval_slice(
            &func.body, args, None, None, &mut env, &mut ops, &mut types, &mut oct,
        );
        let out = func
            .results
            .iter()
            .map(|r| {
                env.get(r)
                    .cloned()
                    .unwrap_or_else(|| AbsVal::scalar(Interval::top()))
            })
            .collect();

        self.scope = prev_scope;
        self.loop_depth = prev_loop_depth;
        (out, arg_ids, oct)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_block(
        &mut self,
        block: &Block,
        args: &[AbsVal],
        carried: Option<&AbsVal>,
        index: Option<Interval>,
        env: &mut HashMap<ValueId, AbsVal>,
        ops: &mut HashMap<ValueId, Op>,
        types: &mut HashMap<ValueId, Type>,
        oct: &mut Octagon,
    ) -> AbsVal {
        self.eval_slice(&block.body, args, carried, index, env, ops, types, oct);
        env.get(&block.result)
            .cloned()
            .unwrap_or_else(|| AbsVal::scalar(Interval::top()))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_slice(
        &mut self,
        instructions: &[Instruction],
        args: &[AbsVal],
        carried: Option<&AbsVal>,
        index: Option<Interval>,
        env: &mut HashMap<ValueId, AbsVal>,
        ops: &mut HashMap<ValueId, Op>,
        types: &mut HashMap<ValueId, Type>,
        oct: &mut Octagon,
    ) {
        for inst in instructions {
            ops.insert(inst.id, inst.op.clone());
            types.insert(inst.id, inst.ty);
            let mut val = self.eval_inst(inst, args, carried, index, env, ops, types, oct);
            if inst.ty == Type::Int && oct.contains(OctVar::Value(inst.id)) {
                sync_int_with_octagon(inst.id, &mut val, oct);
            }
            env.insert(inst.id, val);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_inst(
        &mut self,
        inst: &Instruction,
        args: &[AbsVal],
        carried: Option<&AbsVal>,
        index: Option<Interval>,
        env: &mut HashMap<ValueId, AbsVal>,
        ops: &mut HashMap<ValueId, Op>,
        types: &mut HashMap<ValueId, Type>,
        oct: &mut Octagon,
    ) -> AbsVal {
        let get = |env: &HashMap<ValueId, AbsVal>, id: ValueId| -> AbsVal {
            env.get(&id)
                .cloned()
                .unwrap_or_else(|| AbsVal::scalar(Interval::top()))
        };
        match &inst.op {
            Op::Const(v) => Self::abs_const(v),
            Op::Param(i) => {
                let mut val = self.param_abs(*i);
                for (&prev_id, prev_op) in ops.iter() {
                    if prev_id != inst.id
                        && matches!(prev_op, Op::Param(q) if q == i)
                        && let Some(prev_val) = env.get(&prev_id)
                    {
                        val = intersect_abs(&val, prev_val);
                        if inst.ty == Type::Int && oct.contains(OctVar::Value(prev_id)) {
                            oct.set_eq_offset(OctVar::Value(inst.id), OctVar::Value(prev_id), 0);
                        }
                    }
                }
                val
            }
            Op::Arg(i) => {
                let mut val = args
                    .get(*i as usize)
                    .cloned()
                    .unwrap_or_else(|| self.abstract_of_type(inst.ty, Interval::any_finite()));
                for (&prev_id, prev_op) in ops.iter() {
                    if prev_id != inst.id
                        && matches!(prev_op, Op::Arg(q) if q == i)
                        && let Some(prev_val) = env.get(&prev_id)
                    {
                        val = intersect_abs(&val, prev_val);
                        if inst.ty == Type::Int && oct.contains(OctVar::Value(prev_id)) {
                            oct.set_eq_offset(OctVar::Value(inst.id), OctVar::Value(prev_id), 0);
                        }
                    }
                }
                val
            }
            Op::Sample(i) | Op::AtLinear(i, _) | Op::AtFiltered { input: i, .. } => {
                self.input_abs(*i)
            }
            Op::At(i, address) => {
                if self
                    .module
                    .manifest
                    .inputs
                    .get(*i as usize)
                    .is_some_and(|p| p.ty.shape == Shape::Rows)
                    && types.get(address) == Some(&Type::Int)
                {
                    let in_bounds = proves_rows_index_in_bounds(*address, *i, env, oct);
                    self.record_rows_at_safety(inst.id, in_bounds);
                }
                self.input_abs(*i)
            }
            Op::Part { input, at, path } => {
                if let Some(address) = at
                    && self
                        .module
                        .manifest
                        .inputs
                        .get(*input as usize)
                        .is_some_and(|p| p.ty.shape == Shape::Rows)
                    && types.get(address) == Some(&Type::Int)
                {
                    let in_bounds = proves_rows_index_in_bounds(*address, *input, env, oct);
                    self.record_rows_at_safety(inst.id, in_bounds);
                }
                let mut cur = self.input_abs(*input);
                for step in path {
                    match step {
                        crate::Step::Field(k) => cur = cur.extract(*k as usize),
                        crate::Step::Index(_) => {
                            cur = join_aggregate_elements(&cur)
                                .unwrap_or_else(|| self.unconstrained_for_type(inst.ty));
                            break;
                        }
                    }
                }
                cur
            }
            Op::Domain => self.abstract_of_type(inst.ty, Interval::positive_extent()),
            Op::Count(i) => {
                oct.add_ge(OctVar::Count(*i), 0);
                oct.add_le(OctVar::Count(*i), i64::from(i32::MAX));
                oct.set_eq_offset(OctVar::Value(inst.id), OctVar::Count(*i), 0);
                self.abstract_of_type(inst.ty, Interval::non_negative())
            }
            Op::Lane => {
                if let crate::Mode::Group { size } = self.module.manifest.mode {
                    let hi = f64::from(size.saturating_sub(1));
                    self.abstract_of_type(inst.ty, Interval::range(0.0, hi))
                } else {
                    self.abstract_of_type(inst.ty, Interval::non_negative())
                }
            }
            Op::Coord
            | Op::Element
            | Op::Size(_)
            | Op::Time
            | Op::Clock
            | Op::Rate
            | Op::Queued
            | Op::Scale
            | Op::Window
            | Op::Pads => self.abstract_of_type(inst.ty, Interval::non_negative()),
            Op::Pointer | Op::Wheel | Op::Stick(_) => {
                self.abstract_of_type(inst.ty, Interval::any_finite())
            }
            Op::PointerDown | Op::Button(_) | Op::Key(_) => AbsVal::Bool(AbsBool::Unknown),
            Op::Typed(_) => AbsVal::scalar(Interval::range(0.0, 1_114_111.0)),
            Op::Carried => carried
                .cloned()
                .unwrap_or_else(|| self.abstract_of_type(inst.ty, Interval::any_finite())),
            Op::Index => {
                if self.loop_depth > 0 {
                    oct.set_eq_offset(
                        OctVar::Value(inst.id),
                        OctVar::LoopIndex(self.loop_depth - 1),
                        0,
                    );
                }
                AbsVal::scalar(index.unwrap_or_else(Interval::non_negative))
            }
            Op::Unary(UnaryOp::Neg, a) => {
                let va = get(env, *a);
                if inst.ty == Type::Int {
                    let ai = va.as_interval();
                    let a_const = ai.is_finite() && ai.lo == ai.hi;
                    let (alo, _) = oct_and_iv_bounds(oct, OctVar::Value(*a), ai);
                    let no_overflow = alo.is_some_and(|lo| lo > i64::from(i32::MIN));
                    self.record_overflow_safety(inst.id, no_overflow);
                    if !self.strict_wrapping || no_overflow {
                        if !a_const && oct.contains(OctVar::Value(*a)) {
                            oct.set_neg_offset(OctVar::Value(inst.id), OctVar::Value(*a), 0);
                        }
                        va.map_abs(&mut |s| s.neg())
                    } else {
                        AbsVal::scalar(Interval::i32_range())
                    }
                } else if inst.ty.is_int_kind() {
                    let expected_lanes = inst.ty.lanes().map_or(1, |(n, _)| usize::from(n));
                    let mut lanes_checked = 0usize;
                    let mut all_safe = true;
                    let is_64 = inst.ty.is_64bit();
                    let strict = self.strict_wrapping;
                    let res = va.map_abs(&mut |s| {
                        lanes_checked += 1;
                        let fits = if is_64 {
                            s.iv.is_finite()
                                && s.iv.lo >= -9_007_199_254_740_991.0
                                && s.iv.hi <= 9_007_199_254_740_991.0
                        } else {
                            s.iv.is_finite()
                                && s.iv.lo > f64::from(i32::MIN)
                                && s.iv.hi <= f64::from(i32::MAX)
                        };
                        if !fits {
                            all_safe = false;
                        }
                        if !strict || fits {
                            s.neg()
                        } else if is_64 {
                            AbsScalar::from_interval(Interval::i64_range())
                        } else {
                            AbsScalar::from_interval(Interval::i32_range())
                        }
                    });
                    self.record_overflow_safety(
                        inst.id,
                        all_safe && lanes_checked == expected_lanes,
                    );
                    res
                } else {
                    va.map_abs(&mut |s| s.neg())
                }
            }
            Op::Unary(UnaryOp::Not, a) => AbsVal::Bool(get(env, *a).as_bool().not()),
            Op::Binary(op, a, b) => {
                let va = get(env, *a);
                let vb = get(env, *b);
                let mut affine_no_overflow = false;
                // Record relational integer affine constraints (`id = a ± k`, `id = k - b`)
                // only when the non-constant operand is symbolic (pure constant folding
                // is already exact in `env` and must not waste Octagon slots).
                if inst.ty == Type::Int {
                    let ai = va.as_interval();
                    let bi = vb.as_interval();
                    let a_const = (ai.is_finite() && ai.lo == ai.hi).then(|| ai.lo.trunc() as i64);
                    let b_const = (bi.is_finite() && bi.lo == bi.hi).then(|| bi.lo.trunc() as i64);
                    match op {
                        BinaryOp::Add => {
                            if let Some(k) = b_const
                                && a_const.is_none()
                            {
                                let (alo, ahi) = oct_and_iv_bounds(oct, OctVar::Value(*a), ai);
                                let ok = k == 0
                                    || (k > 0 && ahi.is_some_and(|h| h <= i64::from(i32::MAX) - k))
                                    || (k < 0 && alo.is_some_and(|l| l >= i64::from(i32::MIN) - k));
                                if !self.strict_wrapping || ok {
                                    seed_oct_from_interval(oct, OctVar::Value(*a), ai);
                                    oct.set_eq_offset(OctVar::Value(inst.id), OctVar::Value(*a), k);
                                    affine_no_overflow = ok;
                                }
                            } else if let Some(k) = a_const
                                && b_const.is_none()
                            {
                                let (blo, bhi) = oct_and_iv_bounds(oct, OctVar::Value(*b), bi);
                                let ok = k == 0
                                    || (k > 0 && bhi.is_some_and(|h| h <= i64::from(i32::MAX) - k))
                                    || (k < 0 && blo.is_some_and(|l| l >= i64::from(i32::MIN) - k));
                                if !self.strict_wrapping || ok {
                                    seed_oct_from_interval(oct, OctVar::Value(*b), bi);
                                    oct.set_eq_offset(OctVar::Value(inst.id), OctVar::Value(*b), k);
                                    affine_no_overflow = ok;
                                }
                            }
                        }
                        BinaryOp::Sub => {
                            if let Some(k) = b_const
                                && a_const.is_none()
                                && let Some(neg) = k.checked_neg()
                            {
                                let (alo, ahi) = oct_and_iv_bounds(oct, OctVar::Value(*a), ai);
                                let ok = neg == 0
                                    || (neg > 0
                                        && ahi.is_some_and(|h| h <= i64::from(i32::MAX) - neg))
                                    || (neg < 0
                                        && alo.is_some_and(|l| l >= i64::from(i32::MIN) - neg));
                                if !self.strict_wrapping || ok {
                                    seed_oct_from_interval(oct, OctVar::Value(*a), ai);
                                    oct.set_eq_offset(
                                        OctVar::Value(inst.id),
                                        OctVar::Value(*a),
                                        neg,
                                    );
                                    affine_no_overflow = ok;
                                }
                            } else if let Some(k) = a_const
                                && b_const.is_none()
                            {
                                let (blo, bhi) = oct_and_iv_bounds(oct, OctVar::Value(*b), bi);
                                let ok = blo
                                    .is_some_and(|l| k.saturating_sub(l) <= i64::from(i32::MAX))
                                    && bhi.is_some_and(|h| {
                                        k.saturating_sub(h) >= i64::from(i32::MIN)
                                    });
                                if !self.strict_wrapping || ok {
                                    seed_oct_from_interval(oct, OctVar::Value(*b), bi);
                                    oct.set_neg_offset(
                                        OctVar::Value(inst.id),
                                        OctVar::Value(*b),
                                        k,
                                    );
                                    affine_no_overflow = ok;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                // Check Octagon relational comparisons on `Int` values (`a < b`, `a <= b`, etc.).
                if matches!(
                    op,
                    BinaryOp::Less
                        | BinaryOp::LessEqual
                        | BinaryOp::Greater
                        | BinaryOp::GreaterEqual
                        | BinaryOp::Equal
                        | BinaryOp::NotEqual
                ) && types.get(a) == Some(&Type::Int)
                    && types.get(b) == Some(&Type::Int)
                    && let Some(rel_bool) = oct_compare(oct, *op, *a, *b)
                {
                    return AbsVal::Bool(rel_bool);
                }
                if a == b {
                    match op {
                        BinaryOp::Mul => {
                            if !self.strict_wrapping || !inst.ty.is_int_kind() {
                                return va.map_abs(&mut |x| x.square());
                            }
                        }
                        BinaryOp::Sub => {
                            if inst.ty == Type::Int {
                                oct.set_const(OctVar::Value(inst.id), 0);
                            }
                            if inst.ty.is_int_kind() {
                                self.record_overflow_safety(inst.id, true);
                            }
                            return va.map_scalars(&mut |x| {
                                if x.is_finite() {
                                    Interval::point(0.0)
                                } else {
                                    Interval::top()
                                }
                            });
                        }
                        _ => {}
                    }
                }
                if *op == BinaryOp::Mul && (!self.strict_wrapping || !inst.ty.is_int_kind()) {
                    if matches!(ops.get(a), Some(Op::Unary(UnaryOp::Neg, x)) if x == b) {
                        return vb.map_abs(&mut |x| x.square().neg());
                    }
                    if matches!(ops.get(b), Some(Op::Unary(UnaryOp::Neg, x)) if x == a) {
                        return va.map_abs(&mut |x| x.square().neg());
                    }
                }
                self.eval_binary(
                    inst.id,
                    inst.ty,
                    *op,
                    *a,
                    *b,
                    &va,
                    &vb,
                    oct,
                    affine_no_overflow,
                )
            }
            Op::Construct(parts) => AbsVal::Aggregate(parts.iter().map(|&p| get(env, p)).collect()),
            Op::Extract(src, idx) => get(env, *src).extract(*idx as usize),
            Op::Subscript(array, idx) => {
                if let Some(arr_ty) = types.get(array).copied() {
                    let count = match arr_ty {
                        Type::Struct(si) => self
                            .module
                            .structs
                            .get(si as usize)
                            .map_or(0, |s| s.fields.len()),
                        other => other
                            .order()
                            .or(other.lanes().map(|(n, _)| n))
                            .map_or(0, usize::from),
                    };
                    if count > 0 {
                        let hi = count as i64 - 1;
                        let iv = get(env, *idx).as_interval();
                        let iv_ok = iv.is_finite() && iv.lo >= 0.0 && iv.hi <= hi as f64;
                        let oct_ok = oct.proves_in_const_range(OctVar::Value(*idx), 0, hi);
                        self.record_subscript_safety(inst.id, iv_ok || oct_ok);
                    }
                }
                let src_val = get(env, *array);
                join_aggregate_elements(&src_val)
                    .unwrap_or_else(|| self.unconstrained_for_type(inst.ty))
            }
            Op::Call(callee, cargs) => self.eval_call(inst, *callee, cargs, env, ops, types, oct),
            Op::Intrinsic(intr, iargs) => {
                let ivs: Vec<AbsVal> = iargs.iter().map(|&a| get(env, a)).collect();
                let res = self.eval_intrinsic(inst.id, inst.ty, *intr, &ivs);
                if inst.ty == Type::Int {
                    let vr = OctVar::Value(inst.id);
                    match (*intr, iargs.as_slice()) {
                        (Intrinsic::Min, [a, b])
                            if oct.contains(OctVar::Value(*a))
                                || oct.contains(OctVar::Value(*b)) =>
                        {
                            seed_oct_from_interval(oct, OctVar::Value(*a), ivs[0].as_interval());
                            seed_oct_from_interval(oct, OctVar::Value(*b), ivs[1].as_interval());
                            oct.add_diff_le(vr, OctVar::Value(*a), 0);
                            oct.add_diff_le(vr, OctVar::Value(*b), 0);
                        }
                        (Intrinsic::Max, [a, b])
                            if oct.contains(OctVar::Value(*a))
                                || oct.contains(OctVar::Value(*b)) =>
                        {
                            seed_oct_from_interval(oct, OctVar::Value(*a), ivs[0].as_interval());
                            seed_oct_from_interval(oct, OctVar::Value(*b), ivs[1].as_interval());
                            oct.add_diff_le(OctVar::Value(*a), vr, 0);
                            oct.add_diff_le(OctVar::Value(*b), vr, 0);
                        }
                        (Intrinsic::Clamp, [_, lo, hi])
                            if oct.contains(OctVar::Value(*lo))
                                || oct.contains(OctVar::Value(*hi)) =>
                        {
                            let vlo = OctVar::Value(*lo);
                            let vhi = OctVar::Value(*hi);
                            seed_oct_from_interval(oct, vlo, ivs[1].as_interval());
                            seed_oct_from_interval(oct, vhi, ivs[2].as_interval());
                            oct.add_diff_le(vr, vhi, 0);
                            if oct.proves_diff_le(vlo, vhi, 0) {
                                oct.add_diff_le(vlo, vr, 0);
                            }
                        }
                        (Intrinsic::Abs, [a]) if oct.contains(OctVar::Value(*a)) => {
                            let (lo, _) = oct.bounds(OctVar::Value(*a));
                            if lo.is_some_and(|l| l > i64::from(i32::MIN)) {
                                oct.add_ge(vr, 0);
                            }
                        }
                        _ => {}
                    }
                }
                res
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => self.eval_if(
                *condition, then, otherwise, args, carried, index, env, ops, types, oct,
            ),
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => self.eval_match(
                *scrutinee, arms, otherwise, args, carried, index, env, ops, types, oct,
            ),
            Op::Loop {
                count,
                bound,
                init,
                until,
                body,
            } => self.eval_loop(
                inst.ty,
                *count,
                *bound,
                *init,
                until.as_ref(),
                body,
                args,
                env,
                ops,
                types,
                oct,
            ),
            Op::Each { count, body } => {
                let idx_iv = Interval::range(0.0, f64::from((*count).saturating_sub(1)));
                let loop_var = OctVar::LoopIndex(self.loop_depth);
                self.loop_depth += 1;
                let mut e = env.clone();
                let mut eo = oct.clone();
                eo.add_ge(loop_var, 0);
                eo.add_le(loop_var, i64::from((*count).saturating_sub(1)));
                let elem = self.eval_block(
                    body,
                    args,
                    carried,
                    Some(idx_iv),
                    &mut e,
                    ops,
                    types,
                    &mut eo,
                );
                self.loop_depth -= 1;
                AbsVal::Aggregate(vec![elem; *count as usize])
            }
            Op::Put(_, _, v) | Op::Emit(v) | Op::Exchange(v, _) => get(env, *v),
            Op::Spend(_) => AbsVal::scalar(Interval::non_negative()),
            Op::Look | Op::Meet(_) => AbsVal::Bool(AbsBool::Unknown),
            Op::Lanes { body } => {
                let mut e = env.clone();
                let mut lo = oct.clone();
                self.eval_block(body, args, carried, index, &mut e, ops, types, &mut lo)
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_call(
        &mut self,
        inst: &Instruction,
        callee: u32,
        cargs: &[ValueId],
        env: &HashMap<ValueId, AbsVal>,
        _ops: &HashMap<ValueId, Op>,
        types: &HashMap<ValueId, Type>,
        oct: &mut Octagon,
    ) -> AbsVal {
        let callee_idx = callee as usize;
        let cv: Vec<AbsVal> = cargs
            .iter()
            .map(|&a| {
                let mut v = env
                    .get(&a)
                    .cloned()
                    .unwrap_or_else(|| AbsVal::scalar(Interval::top()));
                if types.get(&a) == Some(&Type::Int) && oct.contains(OctVar::Value(a)) {
                    sync_int_with_octagon(a, &mut v, oct);
                }
                v
            })
            .collect();
        let rel = extract_call_rel(cargs, types, self.module.manifest.inputs.len(), oct);
        if self.record_calls {
            self.observed_calls.push(ObservedCall {
                caller: self.scope,
                call_site: inst.id,
                callee: callee_idx,
                args: cv.clone(),
                rel: rel.clone(),
            });
        }
        let mut ret = if let Some(cached) = self.summaries.get(&callee_idx).and_then(|list| {
            list.iter()
                .find(|e| e.rel == rel && abs_slice_exact_eq(&e.args, &cv))
                .map(|e| e.results.clone())
        }) {
            self.fn_summary_hits += 1;
            cached
                .into_iter()
                .next()
                .unwrap_or_else(|| self.abstract_of_type(inst.ty, Interval::top()))
        } else if let Some(wide) = self.widened_summaries.get(&callee_idx)
            && abs_slice_subsumes(&wide.args, &cv)
        {
            self.fn_summary_hits += 1;
            wide.results
                .first()
                .cloned()
                .unwrap_or_else(|| self.abstract_of_type(inst.ty, Interval::top()))
        } else if let Some(func) = self.module.functions.get(callee_idx) {
            let per_fn_saturated = self
                .summaries
                .get(&callee_idx)
                .is_some_and(|list| list.len() >= MAX_SUMMARIES_PER_FN);
            if per_fn_saturated || self.total_call_evals >= MAX_TOTAL_CALL_EVALS {
                let (wide_args, next_steps) =
                    if let Some(prev) = self.widened_summaries.get(&callee_idx) {
                        let joined: Vec<AbsVal> =
                            prev.args.iter().zip(&cv).map(|(a, b)| a.join(b)).collect();
                        let widened: Vec<AbsVal> = func
                            .args
                            .iter()
                            .zip(prev.args.iter().zip(&joined))
                            .map(|(&pty, (p, j))| {
                                widen_call_arg(pty, p, j, prev.steps, &self.module.structs)
                            })
                            .collect();
                        (widened, prev.steps.saturating_add(1))
                    } else {
                        let mut joined = cv.clone();
                        if let Some(list) = self.summaries.get(&callee_idx) {
                            for entry in list {
                                for (acc, a) in joined.iter_mut().zip(&entry.args) {
                                    *acc = acc.join(a);
                                }
                            }
                        }
                        (joined, 0)
                    };
                let res = self.eval_function_in(
                    FnScope::Helper(callee_idx),
                    func,
                    &wide_args,
                    &CallRelContext::default(),
                );
                self.widened_summaries.insert(
                    callee_idx,
                    WidenedSummaryEntry {
                        args: wide_args,
                        results: res.clone(),
                        steps: next_steps,
                    },
                );
                res.into_iter()
                    .next()
                    .unwrap_or_else(|| self.abstract_of_type(inst.ty, Interval::top()))
            } else {
                self.total_call_evals += 1;
                let res = self.eval_function_in(FnScope::Helper(callee_idx), func, &cv, &rel);
                let list = self.summaries.entry(callee_idx).or_default();
                if list.len() < MAX_SUMMARIES_PER_FN {
                    list.push(FnSummaryEntry {
                        args: cv,
                        rel,
                        results: res.clone(),
                    });
                }
                res.into_iter()
                    .next()
                    .unwrap_or_else(|| self.abstract_of_type(inst.ty, Interval::top()))
            }
        } else {
            self.abstract_of_type(inst.ty, Interval::top())
        };
        if let Some(specs) = self.verified_contracts.get(&callee_idx) {
            for spec in specs {
                apply_verified_ensures_to_result(inst.ty, spec, &mut ret);
            }
        }
        ret
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_if(
        &mut self,
        condition: ValueId,
        then: &Block,
        otherwise: &Block,
        args: &[AbsVal],
        carried: Option<&AbsVal>,
        index: Option<Interval>,
        env: &HashMap<ValueId, AbsVal>,
        ops: &mut HashMap<ValueId, Op>,
        types: &mut HashMap<ValueId, Type>,
        oct: &Octagon,
    ) -> AbsVal {
        let cval = env
            .get(&condition)
            .cloned()
            .unwrap_or_else(|| AbsVal::scalar(Interval::top()))
            .as_bool();
        let eval_arm = |this: &mut Self,
                        block: &Block,
                        taken: bool,
                        ops: &mut HashMap<ValueId, Op>,
                        types: &mut HashMap<ValueId, Type>|
         -> Option<AbsVal> {
            let mut branch_env = env.clone();
            let mut branch_oct = oct.clone();
            refine_for_condition(
                condition,
                taken,
                ops,
                types,
                &mut branch_env,
                &mut branch_oct,
            );
            if branch_oct.is_bottom() {
                return None;
            }
            Some(this.eval_block(
                block,
                args,
                carried,
                index,
                &mut branch_env,
                ops,
                types,
                &mut branch_oct,
            ))
        };
        match cval {
            AbsBool::AlwaysTrue => {
                let mut then_env = env.clone();
                let mut then_oct = oct.clone();
                refine_for_condition(condition, true, ops, types, &mut then_env, &mut then_oct);
                self.eval_block(
                    then,
                    args,
                    carried,
                    index,
                    &mut then_env,
                    ops,
                    types,
                    &mut then_oct,
                )
            }
            AbsBool::AlwaysFalse => {
                let mut else_env = env.clone();
                let mut else_oct = oct.clone();
                refine_for_condition(condition, false, ops, types, &mut else_env, &mut else_oct);
                self.eval_block(
                    otherwise,
                    args,
                    carried,
                    index,
                    &mut else_env,
                    ops,
                    types,
                    &mut else_oct,
                )
            }
            AbsBool::Unknown => {
                let t_res = eval_arm(self, then, true, ops, types);
                let e_res = eval_arm(self, otherwise, false, ops, types);
                match (t_res, e_res) {
                    (Some(t), Some(e)) => t.join(&e),
                    (Some(t), None) => t,
                    (None, Some(e)) => e,
                    (None, None) => {
                        let mut te = env.clone();
                        let mut to = oct.clone();
                        let t = self
                            .eval_block(then, args, carried, index, &mut te, ops, types, &mut to);
                        drop(te);
                        drop(to);
                        let mut ee = env.clone();
                        let mut eo = oct.clone();
                        let e = self.eval_block(
                            otherwise, args, carried, index, &mut ee, ops, types, &mut eo,
                        );
                        t.join(&e)
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_match(
        &mut self,
        scrutinee: ValueId,
        arms: &[(Vec<i32>, Block)],
        otherwise: &Block,
        args: &[AbsVal],
        carried: Option<&AbsVal>,
        index: Option<Interval>,
        env: &HashMap<ValueId, AbsVal>,
        ops: &mut HashMap<ValueId, Op>,
        types: &mut HashMap<ValueId, Type>,
        oct: &Octagon,
    ) -> AbsVal {
        let mut acc = {
            let mut e = env.clone();
            let mut o = oct.clone();
            self.eval_block(otherwise, args, carried, index, &mut e, ops, types, &mut o)
        };
        for (vals, block) in arms {
            let mut e = env.clone();
            let mut o = oct.clone();
            if let (Some(&lo), Some(&hi)) = (vals.iter().min(), vals.iter().max()) {
                o.add_ge(OctVar::Value(scrutinee), i64::from(lo));
                o.add_le(OctVar::Value(scrutinee), i64::from(hi));
                if let Some(prev) = e.get(&scrutinee).cloned() {
                    let refined = prev
                        .as_interval()
                        .intersect(Interval::range(f64::from(lo), f64::from(hi)));
                    e.insert(scrutinee, AbsVal::scalar(refined));
                }
            }
            let arm_val = self.eval_block(block, args, carried, index, &mut e, ops, types, &mut o);
            acc = acc.join(&arm_val);
        }
        acc
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_loop(
        &mut self,
        ty: Type,
        count: u32,
        bound: Option<ValueId>,
        init: ValueId,
        until: Option<&Block>,
        body: &Block,
        args: &[AbsVal],
        env: &HashMap<ValueId, AbsVal>,
        ops: &mut HashMap<ValueId, Op>,
        types: &mut HashMap<ValueId, Type>,
        oct: &Octagon,
    ) -> AbsVal {
        let mut state = env
            .get(&init)
            .cloned()
            .unwrap_or_else(|| AbsVal::scalar(Interval::top()));
        let eff_count = match bound {
            Some(b_id) => {
                let biv = env
                    .get(&b_id)
                    .cloned()
                    .unwrap_or_else(|| AbsVal::scalar(Interval::top()))
                    .as_interval();
                if biv.is_finite() {
                    let b_hi = biv.hi.max(0.0).floor();
                    if b_hi < f64::from(count) {
                        b_hi as u32
                    } else {
                        count
                    }
                } else {
                    count
                }
            }
            None => count,
        };
        if eff_count == 0 {
            return state;
        }
        let loop_var = OctVar::LoopIndex(self.loop_depth);
        self.loop_depth += 1;
        let count_usize = eff_count as usize;
        let result =
            if self.loop_depth <= 6 && count_usize <= 256 && count_usize <= self.unroll_budget {
                self.unroll_budget -= count_usize;
                let mut exited: Option<AbsVal> = if bound.is_some() {
                    Some(state.clone())
                } else {
                    None
                };
                let mut reachable = true;
                for iter in 0..eff_count {
                    let idx = Interval::point(f64::from(iter));
                    let mut iter_oct = oct.clone();
                    iter_oct.set_const(loop_var, i64::from(iter));
                    if let Some(b_id) = bound {
                        iter_oct.add_diff_le(loop_var, OctVar::Value(b_id), -1);
                        if iter_oct.is_bottom() {
                            break;
                        }
                    }
                    if let Some(until_block) = until {
                        let mut ue = env.clone();
                        let mut uo = iter_oct.clone();
                        let uval = self.eval_block(
                            until_block,
                            args,
                            Some(&state),
                            Some(idx),
                            &mut ue,
                            ops,
                            types,
                            &mut uo,
                        );
                        match uval.as_bool() {
                            AbsBool::AlwaysTrue => {
                                exited = Some(match exited {
                                    Some(prev) => prev.join(&state),
                                    None => state.clone(),
                                });
                                reachable = false;
                                break;
                            }
                            AbsBool::AlwaysFalse => {}
                            AbsBool::Unknown => {
                                exited = Some(match exited {
                                    Some(prev) => prev.join(&state),
                                    None => state.clone(),
                                });
                            }
                        }
                    }
                    let mut e = env.clone();
                    let mut bo = iter_oct;
                    state = self.eval_block(
                        body,
                        args,
                        Some(&state),
                        Some(idx),
                        &mut e,
                        ops,
                        types,
                        &mut bo,
                    );
                    if bound.is_some() {
                        exited = Some(match exited {
                            Some(prev) => prev.join(&state),
                            None => state.clone(),
                        });
                    }
                }
                match (exited, reachable) {
                    (Some(ex), true) => ex.join(&state),
                    (Some(ex), false) => ex,
                    (None, _) => state,
                }
            } else {
                let max_idx = Interval::range(0.0, f64::from(eff_count.saturating_sub(1)));
                let mut wide_oct = oct.clone();
                wide_oct.add_ge(loop_var, 0);
                wide_oct.add_le(loop_var, i64::from(eff_count.saturating_sub(1)));
                if let Some(b_id) = bound {
                    wide_oct.add_diff_le(loop_var, OctVar::Value(b_id), -1);
                }
                let mut widened = state.clone();
                let mut converged = false;
                let mut additive_bounds: Option<AbsVal> = None;
                for step in 0..10 {
                    if self.loop_fixpoint_budget == 0 {
                        break;
                    }
                    self.loop_fixpoint_budget -= 1;
                    if let Some(until_block) = until {
                        let mut ue = env.clone();
                        let mut uo = wide_oct.clone();
                        let _ = self.eval_block(
                            until_block,
                            args,
                            Some(&widened),
                            Some(max_idx),
                            &mut ue,
                            ops,
                            types,
                            &mut uo,
                        );
                    }
                    let mut e = env.clone();
                    let mut bo = wide_oct.clone();
                    let next = self.eval_block(
                        body,
                        args,
                        Some(&widened),
                        Some(max_idx),
                        &mut e,
                        ops,
                        types,
                        &mut bo,
                    );
                    if step == 0 {
                        additive_bounds = extract_additive_loop_bounds(
                            body,
                            ty,
                            eff_count,
                            &state,
                            &e,
                            &self.module.structs,
                            self.strict_wrapping,
                        );
                    }
                    let mut joined = widened.join(&next);
                    if let Some(add_b) = &additive_bounds {
                        joined = apply_additive_bounds(&joined, add_b);
                    }
                    if intervals_equal(&widened, &joined) {
                        widened = joined;
                        converged = true;
                        break;
                    }
                    widened = if step < 3 {
                        joined
                    } else {
                        let w = widen_for_type(ty, &widened, &joined, &self.module.structs);
                        if let Some(add_b) = &additive_bounds {
                            apply_additive_bounds(&w, add_b)
                        } else {
                            w
                        }
                    };
                }
                if !converged {
                    widened = fallback_top_for_type(ty, &self.module.structs);
                    if let Some(until_block) = until {
                        let mut ue = env.clone();
                        let mut uo = wide_oct.clone();
                        let _ = self.eval_block(
                            until_block,
                            args,
                            Some(&widened),
                            Some(max_idx),
                            &mut ue,
                            ops,
                            types,
                            &mut uo,
                        );
                    }
                    let mut e = env.clone();
                    let mut bo = wide_oct;
                    let _ = self.eval_block(
                        body,
                        args,
                        Some(&widened),
                        Some(max_idx),
                        &mut e,
                        ops,
                        types,
                        &mut bo,
                    );
                }
                widened
            };
        self.loop_depth -= 1;
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_binary(
        &mut self,
        id: ValueId,
        ty: Type,
        op: BinaryOp,
        a_id: ValueId,
        b_id: ValueId,
        a: &AbsVal,
        b: &AbsVal,
        oct: &mut Octagon,
        affine_no_overflow: bool,
    ) -> AbsVal {
        let strict = self.strict_wrapping;
        let bound_int = |iv: Interval| -> Interval {
            match ty.scalar() {
                Some(Type::Int) => {
                    if strict
                        && !affine_no_overflow
                        && (!iv.is_finite()
                            || iv.lo < f64::from(i32::MIN)
                            || iv.hi > f64::from(i32::MAX))
                    {
                        Interval::i32_range()
                    } else {
                        iv.clamp_i32()
                    }
                }
                Some(Type::Long) => {
                    if strict
                        && (!iv.is_finite()
                            || iv.lo < -9007199254740991.0
                            || iv.hi > 9007199254740991.0)
                    {
                        Interval::i64_range()
                    } else {
                        iv.clamp_i64()
                    }
                }
                _ => iv,
            }
        };
        match op {
            BinaryOp::Add | BinaryOp::Sub => {
                let is_int = ty.is_int_kind();
                let is_64 = ty.is_64bit();
                let expected_lanes = ty.lanes().map_or(1, |(n, _)| usize::from(n));
                let mut lanes_checked = 0usize;
                let mut all_safe = is_int;
                let (a_tight, b_tight) = if ty == Type::Int {
                    (
                        tighten_scalar_int_with_oct(oct, a_id, a.as_interval()),
                        tighten_scalar_int_with_oct(oct, b_id, b.as_interval()),
                    )
                } else {
                    (None, None)
                };
                let res = a.zip_scalars(b, &mut |x, y| {
                    lanes_checked += 1;
                    let xe = a_tight.unwrap_or(x);
                    let ye = b_tight.unwrap_or(y);
                    if is_int {
                        let lane_ok = (ty == Type::Int && affine_no_overflow)
                            || int_binop_no_overflow(op, is_64, xe, ye);
                        if !lane_ok {
                            all_safe = false;
                        }
                    }
                    let raw = if op == BinaryOp::Add {
                        xe.add(ye)
                    } else {
                        xe.sub(ye)
                    };
                    bound_int(raw)
                });
                if is_int {
                    self.record_overflow_safety(id, all_safe && lanes_checked == expected_lanes);
                }
                res
            }
            BinaryOp::Mul => {
                let is_int = ty.is_int_kind();
                let is_64 = ty.is_64bit();
                let expected_lanes = ty.lanes().map_or(1, |(n, _)| usize::from(n));
                let mut lanes_checked = 0usize;
                let mut all_safe = is_int;
                let (a_tight, b_tight) = if ty == Type::Int {
                    (
                        tighten_scalar_int_with_oct(oct, a_id, a.as_interval()),
                        tighten_scalar_int_with_oct(oct, b_id, b.as_interval()),
                    )
                } else {
                    (None, None)
                };
                let res = a.zip_abs(b, &mut |x, y| {
                    lanes_checked += 1;
                    let xe = a_tight.unwrap_or(x.iv);
                    let ye = b_tight.unwrap_or(y.iv);
                    if is_int && !int_binop_no_overflow(BinaryOp::Mul, is_64, xe, ye) {
                        all_safe = false;
                    }
                    let mut m = AbsScalar { iv: xe, ..x }.mul(AbsScalar { iv: ye, ..y });
                    let orig = m.iv;
                    m.iv = bound_int(orig);
                    if strict && is_int && (m.iv.lo != orig.lo || m.iv.hi != orig.hi) {
                        m.nonzero = false;
                        m.min_abs = 0.0;
                    } else if m.iv.contains_zero() && !m.nonzero {
                        m.min_abs = 0.0;
                    }
                    m
                });
                if is_int {
                    self.record_overflow_safety(id, all_safe && lanes_checked == expected_lanes);
                }
                res
            }
            BinaryOp::Div | BinaryOp::Rem => {
                self.div_sites_checked += 1;
                let oct_nonzero = ty == Type::Int && oct.proves_nonzero(OctVar::Value(b_id));
                let mut any_zero = false;
                let mut all_int_safe = ty.is_int_kind();
                let mut lanes_checked = 0usize;
                let expected_lanes = ty.lanes().map_or(1, |(n, _)| usize::from(n));
                let is_64 = ty.is_64bit();
                let res = a.zip_abs(b, &mut |x, y| {
                    lanes_checked += 1;
                    let y_eff = if oct_nonzero { y.with_nonzero(true) } else { y };
                    let (q, safe) = x.div(y_eff);
                    if !safe {
                        any_zero = true;
                        all_int_safe = false;
                    } else if ty.is_int_kind() {
                        if is_64 {
                            // 64-bit Long: require strictly positive or <= -2 so i64::MIN / -1
                            // is impossible without relying on f64 precision near i64::MIN.
                            let safe_64 =
                                y_eff.iv.is_finite() && (y_eff.iv.lo >= 1.0 || y_eff.iv.hi <= -2.0);
                            if !safe_64 {
                                all_int_safe = false;
                            }
                        } else {
                            // 32-bit Int: safe iff divisor != 0 (checked above) AND
                            // cannot hit i32::MIN / -1.
                            let a_not_min = x.iv.is_finite() && x.iv.lo > f64::from(i32::MIN);
                            let b_not_neg1 =
                                y_eff.iv.is_finite() && (y_eff.iv.lo > -1.0 || y_eff.iv.hi < -1.0);
                            if !a_not_min && !b_not_neg1 {
                                all_int_safe = false;
                            }
                        }
                    }
                    if op == BinaryOp::Rem && safe && y_eff.iv.is_finite() {
                        if ty.is_int_kind() {
                            let max_mag = (y_eff.iv.abs().hi.trunc() - 1.0).max(0.0);
                            let rem_iv = if x.iv.is_finite() && x.iv.lo >= 0.0 {
                                Interval::range(0.0, max_mag.min(x.iv.hi.trunc()))
                            } else if x.iv.is_finite() && x.iv.hi <= 0.0 {
                                Interval::range((-max_mag).max(x.iv.lo.trunc()), 0.0)
                            } else {
                                Interval::range(-max_mag, max_mag)
                            };
                            AbsScalar::from_interval(rem_iv)
                        } else {
                            let bound = y_eff.iv.abs().hi;
                            AbsScalar::from_interval(Interval::range(-bound, bound))
                        }
                    } else if op == BinaryOp::Div && ty.is_int_kind() && q.iv.is_finite() {
                        let lo = q.iv.lo.trunc();
                        let hi = q.iv.hi.trunc();
                        AbsScalar {
                            iv: Interval::range(lo.min(hi), lo.max(hi)),
                            ..q
                        }
                    } else {
                        q
                    }
                });
                if lanes_checked != expected_lanes {
                    any_zero = true;
                    all_int_safe = false;
                }
                if ty.is_int_kind() {
                    self.record_div_safety(id, all_int_safe && !any_zero);
                }
                if any_zero {
                    let bi = b.as_interval();
                    self.record_div_zero_risk(format!(
                        "{id}: divisor interval [{}, {}] contains 0",
                        bi.lo, bi.hi
                    ));
                }
                let _ = a_id;
                res
            }
            BinaryOp::BitAnd => {
                let int_fallback = int_range_for(ty);
                a.zip_scalars(b, &mut |x, y| {
                    let x_nn = x.is_finite() && x.lo >= 0.0;
                    let y_nn = y.is_finite() && y.lo >= 0.0;
                    let clamp_hi = |h: f64| {
                        if ty.scalar() == Some(Type::Int) {
                            h.min(f64::from(i32::MAX))
                        } else {
                            h
                        }
                    };
                    match (x_nn, y_nn) {
                        (true, true) => Interval::range(0.0, clamp_hi(x.hi.min(y.hi))),
                        (true, false) => Interval::range(0.0, clamp_hi(x.hi)),
                        (false, true) => Interval::range(0.0, clamp_hi(y.hi)),
                        (false, false) => int_fallback,
                    }
                })
            }
            BinaryOp::BitOr => {
                let int_fallback = int_range_for(ty);
                a.zip_scalars(b, &mut |x, y| {
                    if ty.scalar() == Some(Type::Int)
                        && x.is_finite()
                        && y.is_finite()
                        && x.lo >= 0.0
                        && y.lo >= 0.0
                        && x.hi <= f64::from(i32::MAX)
                        && y.hi <= f64::from(i32::MAX)
                    {
                        let xm = x.hi.trunc() as u32;
                        let ym = y.hi.trunc() as u32;
                        let combined = xm | ym;
                        let hi = if combined == 0 {
                            0u32
                        } else {
                            u32::MAX >> combined.leading_zeros()
                        };
                        let lo = x.lo.trunc().max(y.lo.trunc());
                        Interval::range(lo, f64::from(hi))
                    } else {
                        int_fallback
                    }
                })
            }
            BinaryOp::BitXor => {
                let int_fallback = int_range_for(ty);
                a.zip_scalars(b, &mut |x, y| {
                    if ty.scalar() == Some(Type::Int)
                        && x.is_finite()
                        && y.is_finite()
                        && x.lo >= 0.0
                        && y.lo >= 0.0
                        && x.hi <= f64::from(i32::MAX)
                        && y.hi <= f64::from(i32::MAX)
                    {
                        let xm = x.hi.trunc() as u32;
                        let ym = y.hi.trunc() as u32;
                        let combined = xm | ym;
                        let hi = if combined == 0 {
                            0u32
                        } else {
                            u32::MAX >> combined.leading_zeros()
                        };
                        Interval::range(0.0, f64::from(hi))
                    } else {
                        int_fallback
                    }
                })
            }
            BinaryOp::Shl => {
                let int_fallback = int_range_for(ty);
                a.zip_scalars(b, &mut |x, y| {
                    if x.is_finite() && y.is_finite() && x.lo >= 0.0 && y.lo >= 0.0 && y.hi <= 30.0
                    {
                        let lo = x.lo.trunc() * (1u64 << (y.lo.trunc() as u32)) as f64;
                        let hi = x.hi.trunc() * (1u64 << (y.hi.trunc() as u32)) as f64;
                        if hi <= i32::MAX as f64 {
                            return Interval::range(lo, hi);
                        }
                    }
                    int_fallback
                })
            }
            BinaryOp::Shr => {
                let int_fallback = int_range_for(ty);
                a.zip_scalars(b, &mut |x, y| {
                    if ty.scalar() == Some(Type::Int)
                        && x.is_finite()
                        && y.is_finite()
                        && x.lo >= f64::from(i32::MIN)
                        && x.hi <= f64::from(i32::MAX)
                        && y.lo >= 0.0
                        && y.hi <= 31.0
                    {
                        let xlo = x.lo.trunc() as i32;
                        let xhi = x.hi.trunc() as i32;
                        let ylo = y.lo.trunc() as u32;
                        let yhi = y.hi.trunc() as u32;
                        let lo = (xlo >> ylo).min(xlo >> yhi);
                        let hi = (xhi >> ylo).max(xhi >> yhi);
                        return Interval::range(f64::from(lo), f64::from(hi));
                    }
                    int_fallback
                })
            }
            BinaryOp::Ushr => {
                let int_fallback = int_range_for(ty);
                a.zip_scalars(b, &mut |x, y| {
                    if ty.scalar() == Some(Type::Int)
                        && y.is_finite()
                        && y.lo >= 0.0
                        && y.hi <= 31.0
                    {
                        let ylo = y.lo.trunc() as u32;
                        let yhi = y.hi.trunc() as u32;
                        if x.is_finite() && x.lo >= 0.0 && x.hi <= f64::from(i32::MAX) {
                            let xlo = x.lo.trunc() as u32;
                            let xhi = x.hi.trunc() as u32;
                            return Interval::range(f64::from(xlo >> yhi), f64::from(xhi >> ylo));
                        }
                        if ylo >= 1 {
                            return Interval::range(0.0, f64::from(u32::MAX >> ylo));
                        }
                    }
                    int_fallback
                })
            }
            BinaryOp::Less => {
                let (x, y) = (a.as_interval(), b.as_interval());
                AbsVal::Bool(if x.is_finite() && y.is_finite() {
                    if x.hi < y.lo {
                        AbsBool::AlwaysTrue
                    } else if x.lo >= y.hi {
                        AbsBool::AlwaysFalse
                    } else {
                        AbsBool::Unknown
                    }
                } else {
                    AbsBool::Unknown
                })
            }
            BinaryOp::LessEqual => {
                let (x, y) = (a.as_interval(), b.as_interval());
                AbsVal::Bool(if x.is_finite() && y.is_finite() {
                    if x.hi <= y.lo {
                        AbsBool::AlwaysTrue
                    } else if x.lo > y.hi {
                        AbsBool::AlwaysFalse
                    } else {
                        AbsBool::Unknown
                    }
                } else {
                    AbsBool::Unknown
                })
            }
            BinaryOp::Greater => {
                self.eval_binary(id, ty, BinaryOp::Less, b_id, a_id, b, a, oct, false)
            }
            BinaryOp::GreaterEqual => {
                self.eval_binary(id, ty, BinaryOp::LessEqual, b_id, a_id, b, a, oct, false)
            }
            BinaryOp::Equal => {
                let (x, y) = (a.as_interval(), b.as_interval());
                AbsVal::Bool(if x.is_finite() && y.is_finite() {
                    if x.lo == x.hi && y.lo == y.hi && x.lo == y.lo {
                        AbsBool::AlwaysTrue
                    } else if x.hi < y.lo || y.hi < x.lo {
                        AbsBool::AlwaysFalse
                    } else {
                        AbsBool::Unknown
                    }
                } else {
                    AbsBool::Unknown
                })
            }
            BinaryOp::NotEqual => AbsVal::Bool(
                self.eval_binary(id, ty, BinaryOp::Equal, a_id, b_id, a, b, oct, false)
                    .as_bool()
                    .not(),
            ),
            BinaryOp::And => AbsVal::Bool(a.as_bool().and(b.as_bool())),
            BinaryOp::Or => AbsVal::Bool(a.as_bool().or(b.as_bool())),
        }
    }

    fn eval_intrinsic(
        &mut self,
        id: ValueId,
        ty: Type,
        intr: Intrinsic,
        args: &[AbsVal],
    ) -> AbsVal {
        match (intr, args) {
            (Intrinsic::StopGrad, [x]) => x.clone(),
            (Intrinsic::Abs, [x]) => {
                let strict = self.strict_wrapping;
                x.map_abs(&mut |s| {
                    if strict && ty.is_int_kind() {
                        if ty.is_64bit() {
                            if !s.iv.is_finite()
                                || s.iv.lo <= -9007199254740991.0
                                || s.iv.hi >= 9007199254740991.0
                            {
                                return AbsScalar::from_interval(Interval::i64_range());
                            }
                        } else if !s.iv.is_finite() || s.iv.lo <= f64::from(i32::MIN) {
                            return AbsScalar::from_interval(Interval::i32_range());
                        }
                    }
                    s.abs()
                })
            }
            (Intrinsic::Sin | Intrinsic::Cos, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(-1.0, 1.0)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Tanh | Intrinsic::Sign, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(-1.0, 1.0)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Cosh, [x]) => x.map_scalars(&mut |iv| {
                let max_abs = iv.lo.abs().max(iv.hi.abs());
                if iv.is_finite() && max_abs <= 80.0 {
                    let min_abs = if iv.lo <= 0.0 && iv.hi >= 0.0 {
                        0.0
                    } else {
                        iv.lo.abs().min(iv.hi.abs())
                    };
                    Interval::range(min_abs.cosh(), max_abs.cosh())
                } else {
                    Interval {
                        lo: 1.0,
                        hi: f64::INFINITY,
                        may_be_nan: iv.may_be_nan,
                        may_be_inf: true,
                    }
                }
            }),
            (Intrinsic::Atan, [x]) => x.map_scalars(&mut |iv| {
                if !iv.may_be_nan {
                    Interval::range(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Atan2, [y, x]) => y.zip_scalars(x, &mut |yi, xi| {
                if !yi.may_be_nan && !xi.may_be_nan {
                    Interval::range(-std::f64::consts::PI, std::f64::consts::PI)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Fract, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(0.0, 1.0)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Floor, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(iv.lo.floor(), iv.hi.floor())
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Ceil, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(iv.lo.ceil(), iv.hi.ceil())
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Round, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(iv.lo.round(), iv.hi.round())
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Trunc, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(iv.lo.trunc(), iv.hi.trunc())
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Sqrt, [x]) => {
                let mut neg_risk = false;
                let res = x.map_scalars(&mut |iv| {
                    if iv.may_be_nan || iv.lo < 0.0 {
                        neg_risk = true;
                        Interval::top()
                    } else if !iv.is_finite() {
                        Interval {
                            lo: iv.lo.sqrt(),
                            hi: f64::INFINITY,
                            may_be_nan: false,
                            may_be_inf: true,
                        }
                    } else {
                        Interval::range(iv.lo.sqrt(), iv.hi.sqrt())
                    }
                });
                if neg_risk {
                    self.record_domain_fault(format!("{id}: sqrt operand may be negative"));
                }
                res
            }
            (Intrinsic::Log | Intrinsic::Log2, [x]) => {
                let mut dom_risk = false;
                let res = x.map_scalars(&mut |iv| {
                    if iv.may_be_nan || iv.lo <= 0.0 {
                        dom_risk = true;
                        Interval::top()
                    } else if !iv.is_finite() {
                        let lo = if intr == Intrinsic::Log {
                            iv.lo.ln()
                        } else {
                            iv.lo.log2()
                        };
                        Interval {
                            lo,
                            hi: f64::INFINITY,
                            may_be_nan: false,
                            may_be_inf: true,
                        }
                    } else if intr == Intrinsic::Log {
                        Interval::range(iv.lo.ln(), iv.hi.ln())
                    } else {
                        Interval::range(iv.lo.log2(), iv.hi.log2())
                    }
                });
                if dom_risk {
                    self.record_domain_fault(format!("{id}: log operand may be <= 0"));
                }
                res
            }
            (Intrinsic::Asin | Intrinsic::Acos, [x]) => {
                let mut dom_risk = false;
                let res = x.map_scalars(&mut |iv| {
                    if !iv.is_finite() || iv.lo < -1.0 || iv.hi > 1.0 {
                        dom_risk = true;
                        Interval::top()
                    } else if intr == Intrinsic::Asin {
                        Interval::range(iv.lo.asin(), iv.hi.asin())
                    } else {
                        Interval::range(iv.hi.acos(), iv.lo.acos())
                    }
                });
                if dom_risk {
                    self.record_domain_fault(format!(
                        "{id}: inverse trig operand may exceed [-1, 1]"
                    ));
                }
                res
            }
            (Intrinsic::Exp, [x]) => x.map_scalars(&mut |iv| {
                if !iv.may_be_nan && iv.hi <= 80.0 {
                    Interval::range(iv.lo.exp(), iv.hi.exp())
                } else {
                    Interval {
                        lo: 0.0,
                        hi: f64::INFINITY,
                        may_be_nan: iv.may_be_nan,
                        may_be_inf: true,
                    }
                }
            }),
            (Intrinsic::Exp2, [x]) => x.map_scalars(&mut |iv| {
                if !iv.may_be_nan && iv.hi <= 120.0 {
                    Interval::range(iv.lo.exp2(), iv.hi.exp2())
                } else {
                    Interval {
                        lo: 0.0,
                        hi: f64::INFINITY,
                        may_be_nan: iv.may_be_nan,
                        may_be_inf: true,
                    }
                }
            }),
            (Intrinsic::Pow, [base, exp]) => {
                let mut domain_fault = false;
                let out = base.zip_scalars(exp, &mut |b, e| {
                    if b.is_finite() && e.is_finite() {
                        if b.lo >= 0.0 && e.lo == 0.0 && e.hi == 0.0 {
                            return Interval::point(1.0);
                        }
                        if b.lo > 0.0 || (b.lo >= 0.0 && e.lo > 0.0) {
                            let c1 = b.lo.powf(e.lo);
                            let c2 = b.lo.powf(e.hi);
                            let c3 = b.hi.powf(e.lo);
                            let c4 = b.hi.powf(e.hi);
                            let lo = c1.min(c2).min(c3).min(c4);
                            let hi = c1.max(c2).max(c3).max(c4);
                            if lo.is_finite()
                                && hi.is_finite()
                                && lo.abs() <= f32::MAX as f64
                                && hi.abs() <= f32::MAX as f64
                            {
                                return Interval::range(lo, hi);
                            }
                            return Interval {
                                lo: if lo.is_finite() { lo } else { 0.0 },
                                hi: f64::INFINITY,
                                may_be_nan: false,
                                may_be_inf: true,
                            };
                        }
                    }
                    if b.lo < 0.0 || (b.contains_zero() && e.lo <= 0.0) {
                        domain_fault = true;
                    }
                    Interval::top()
                });
                if domain_fault {
                    self.record_domain_fault(format!(
                        "{id}: pow base/exponent domain may yield NaN or Inf"
                    ));
                }
                out
            }
            (Intrinsic::Min, [a, b]) => a.zip_scalars(b, &mut |x, y| x.min(y)),
            (Intrinsic::Max, [a, b]) => a.zip_scalars(b, &mut |x, y| x.max(y)),
            (Intrinsic::Step, [_, _]) => self.abstract_of_type(ty, Interval::range(0.0, 1.0)),
            (Intrinsic::Smoothstep, [_, _, _]) => {
                self.abstract_of_type(ty, Interval::range(0.0, 1.0))
            }
            (Intrinsic::Clamp, [x, lo, hi]) => {
                let lo_x = x.zip_scalars(lo, &mut |a, l| a.max(l));
                lo_x.zip_scalars(hi, &mut |a, h| a.min(h))
            }
            (Intrinsic::Fma, [a, b, c]) => {
                let prod = a.zip_scalars(b, &mut |x, y| x.mul(y));
                prod.zip_scalars(c, &mut |x, y| x.add(y))
            }
            (Intrinsic::Mix, [a, b, t]) => {
                let ti = t.as_interval();
                if ti.is_finite() && ti.lo >= 0.0 && ti.hi <= 1.0 {
                    a.zip_scalars(b, &mut |x, y| x.join(y))
                } else {
                    let diff = b.zip_scalars(a, &mut |x, y| x.sub(y));
                    let scaled = diff.zip_scalars(t, &mut |x, y| x.mul(y));
                    a.zip_scalars(&scaled, &mut |x, y| x.add(y))
                }
            }
            (Intrinsic::Popcount | Intrinsic::Clz | Intrinsic::Ctz, [_]) => {
                self.abstract_of_type(ty, Interval::range(0.0, 32.0))
            }
            (Intrinsic::Udiv | Intrinsic::Urem, [_, b]) => {
                self.div_sites_checked += 1;
                let bs = b.as_scalar();
                if bs.iv.contains_zero() && !bs.nonzero && bs.min_abs == 0.0 {
                    self.record_div_zero_risk(format!("{id}: unsigned divisor may be 0"));
                }
                self.abstract_of_type(ty, Interval::non_negative())
            }
            (Intrinsic::ToFloat | Intrinsic::ToDouble, [x]) => match x {
                AbsVal::Bool(_) => AbsVal::Scalar(x.as_scalar()),
                _ => x.clone(),
            },
            (Intrinsic::ToInt | Intrinsic::ToLong, [x]) => {
                let is_64 = intr == Intrinsic::ToLong;
                let trunc_scalar = |iv: Interval| -> Interval {
                    if !iv.is_finite() {
                        return if is_64 {
                            Interval::i64_range()
                        } else {
                            Interval::i32_range()
                        };
                    }
                    let lo = iv.lo.trunc();
                    let hi = iv.hi.trunc();
                    if is_64 {
                        if lo < -9007199254740991.0 || hi > 9007199254740991.0 {
                            Interval::i64_range()
                        } else {
                            Interval::range(lo, hi)
                        }
                    } else if lo < f64::from(i32::MIN) || hi > f64::from(i32::MAX) {
                        Interval::i32_range()
                    } else {
                        Interval::range(lo, hi)
                    }
                };
                match x {
                    AbsVal::Bool(_) => AbsVal::Scalar(x.as_scalar()),
                    _ => x.map_scalars(&mut |iv| trunc_scalar(iv)),
                }
            }
            _ => {
                let fallback = match ty.scalar() {
                    Some(Type::Int) => Interval::i32_range(),
                    Some(Type::Long) => Interval::i64_range(),
                    _ => Interval::top(),
                };
                self.abstract_of_type(ty, fallback)
            }
        }
    }

    fn record_div_zero_risk(&mut self, msg: String) {
        if !self.div_zero_risks.contains(&msg) {
            self.div_zero_risks.push(msg);
        }
    }

    fn record_domain_fault(&mut self, msg: String) {
        if !self.domain_faults.contains(&msg) {
            self.domain_faults.push(msg);
        }
    }
}

fn join_aggregate_elements(val: &AbsVal) -> Option<AbsVal> {
    let AbsVal::Aggregate(elems) = val else {
        return None;
    };
    let mut iter = elems.iter();
    let first = iter.next()?.clone();
    Some(iter.fold(first, |acc, elem| acc.join(elem)))
}

fn is_integer_value(id: ValueId, types: &HashMap<ValueId, Type>) -> bool {
    matches!(types.get(&id).copied(), Some(Type::Int | Type::Long))
}

fn refine_abs_operand(
    abs_val_id: ValueId,
    eff: BinaryOp,
    bound: Interval,
    ops: &HashMap<ValueId, Op>,
    env: &mut HashMap<ValueId, AbsVal>,
) {
    let Some(Op::Intrinsic(Intrinsic::Abs, iargs)) = ops.get(&abs_val_id) else {
        return;
    };
    let Some(&inner_id) = iargs.first() else {
        return;
    };
    let Some(inner_prev) = env.get(&inner_id).map(AbsVal::as_scalar) else {
        return;
    };
    match eff {
        BinaryOp::Greater if bound.lo >= 0.0 => {
            let mut next = inner_prev;
            next.nonzero = true;
            if bound.lo > 0.0 {
                next.min_abs = next.min_abs.max(bound.lo);
            }
            env.insert(inner_id, AbsVal::Scalar(next));
        }
        BinaryOp::GreaterEqual if bound.lo > 0.0 => {
            env.insert(inner_id, AbsVal::Scalar(inner_prev.with_min_abs(bound.lo)));
        }
        BinaryOp::Less | BinaryOp::LessEqual if bound.hi >= 0.0 => {
            let narrowed = inner_prev
                .iv
                .intersect(Interval::range(-bound.hi, bound.hi));
            let mut next = AbsScalar::from_interval(narrowed);
            if inner_prev.nonzero {
                next.nonzero = true;
                next.min_abs = next.min_abs.max(inner_prev.min_abs);
            }
            env.insert(inner_id, AbsVal::Scalar(next));
        }
        BinaryOp::NotEqual if bound.lo == 0.0 && bound.hi == 0.0 => {
            env.insert(inner_id, AbsVal::Scalar(inner_prev.with_nonzero(false)));
        }
        _ => {}
    }
}

/// Seeds finite integer `[lo, hi]` bounds from an `Interval` into `oct` when a
/// symbolic variable first enters a relational Octagon constraint.
fn seed_oct_from_interval(oct: &mut Octagon, var: OctVar, iv: Interval) {
    if !iv.is_finite() {
        return;
    }
    let lo = iv.lo.ceil();
    let hi = iv.hi.floor();
    if lo >= f64::from(i32::MIN) && lo <= f64::from(i32::MAX) {
        oct.add_ge(var, lo as i64);
    }
    if hi >= f64::from(i32::MIN) && hi <= f64::from(i32::MAX) {
        oct.add_le(var, hi as i64);
    }
}

/// Proves `0 <= address < count(input)` either directly via relational Octagon
/// constraints or by combining `env[address]`'s finite integer interval with
/// `Octagon`'s lower bound on `Count(input)` (covers unrolled constant offsets
/// like `i + 1` without allocating extra Octagon variables).
fn proves_rows_index_in_bounds(
    address: ValueId,
    input: u32,
    env: &HashMap<ValueId, AbsVal>,
    oct: &mut Octagon,
) -> bool {
    let count_var = OctVar::Count(input);
    if oct.proves_in_range(OctVar::Value(address), 0, count_var) {
        return true;
    }
    let Some(val) = env.get(&address) else {
        return false;
    };
    let iv = val.as_interval();
    if !iv.is_finite() || iv.lo < 0.0 || iv.hi > f64::from(i32::MAX) {
        return false;
    }
    let hi = iv.hi.floor() as i64;
    oct.bounds(count_var).0.is_some_and(|c_lo| hi < c_lo)
}

/// Synchronizes tight integer `[lo, hi]` bounds bidirectionally between
/// `AbsVal` and the relational [`Octagon`].
fn sync_int_with_octagon(id: ValueId, val: &mut AbsVal, oct: &mut Octagon) {
    let var = OctVar::Value(id);
    if !oct.contains(var) {
        return;
    }
    if let AbsVal::Scalar(s) = val {
        seed_oct_from_interval(oct, var, s.iv);
        let (olo, ohi) = oct.bounds(var);
        if olo.is_some() || ohi.is_some() {
            let lo = olo.map_or(f64::NEG_INFINITY, |v| v as f64);
            let hi = ohi.map_or(f64::INFINITY, |v| v as f64);
            let narrowed = s.iv.intersect(Interval::range(lo, hi)).clamp_i32();
            let mut next = AbsScalar::from_interval(narrowed);
            if s.nonzero || oct.proves_nonzero(var) {
                next = next.with_nonzero(true);
            }
            *s = next;
        }
    }
}

/// Evaluates an integer comparison using relational [`Octagon`] facts when
/// intervals alone cannot decide it (e.g. `a < b` proved by `a - b <= -1`).
fn oct_compare(oct: &mut Octagon, op: BinaryOp, a: ValueId, b: ValueId) -> Option<AbsBool> {
    let va = OctVar::Value(a);
    let vb = OctVar::Value(b);
    if !oct.contains(va) || !oct.contains(vb) {
        return None;
    }
    match op {
        BinaryOp::Less => {
            if oct.proves_diff_le(va, vb, -1) {
                Some(AbsBool::AlwaysTrue)
            } else if oct.proves_diff_le(vb, va, 0) {
                Some(AbsBool::AlwaysFalse)
            } else {
                None
            }
        }
        BinaryOp::LessEqual => {
            if oct.proves_diff_le(va, vb, 0) {
                Some(AbsBool::AlwaysTrue)
            } else if oct.proves_diff_le(vb, va, -1) {
                Some(AbsBool::AlwaysFalse)
            } else {
                None
            }
        }
        BinaryOp::Greater => oct_compare(oct, BinaryOp::Less, b, a),
        BinaryOp::GreaterEqual => oct_compare(oct, BinaryOp::LessEqual, b, a),
        BinaryOp::Equal => {
            if oct.proves_diff_le(va, vb, 0) && oct.proves_diff_le(vb, va, 0) {
                Some(AbsBool::AlwaysTrue)
            } else if oct.proves_diff_le(va, vb, -1) || oct.proves_diff_le(vb, va, -1) {
                Some(AbsBool::AlwaysFalse)
            } else {
                None
            }
        }
        BinaryOp::NotEqual => oct_compare(oct, BinaryOp::Equal, a, b).map(AbsBool::not),
        _ => None,
    }
}

/// Extracts proved interprocedural relational constraints on `Int` arguments
/// at a call site so helper functions preserve relational bounds across calls.
fn extract_call_rel(
    cargs: &[ValueId],
    types: &HashMap<ValueId, Type>,
    input_count: usize,
    oct: &mut Octagon,
) -> CallRelContext {
    let mut rel = CallRelContext::default();
    let int_args: Vec<(usize, ValueId)> = cargs
        .iter()
        .enumerate()
        .filter(|(_, id)| types.get(id) == Some(&Type::Int) && oct.contains(OctVar::Value(**id)))
        .map(|(i, &id)| (i, id))
        .collect();
    for &(ia, va) in &int_args {
        for inp in 0..input_count {
            if oct.proves_lt(OctVar::Value(va), OctVar::Count(inp as u32)) {
                rel.arg_lt_count.push((ia, inp as u32));
            }
        }
        for &(ib, vb) in &int_args {
            if ia == ib {
                continue;
            }
            if oct.proves_diff_le(OctVar::Value(va), OctVar::Value(vb), -1) {
                rel.arg_diffs.push((ia, ib, -1));
            } else if oct.proves_diff_le(OctVar::Value(va), OctVar::Value(vb), 0) {
                rel.arg_diffs.push((ia, ib, 0));
            }
        }
    }
    rel
}

fn abs_val_exact_eq(a: &AbsVal, b: &AbsVal) -> bool {
    match (a, b) {
        (AbsVal::Scalar(x), AbsVal::Scalar(y)) => {
            x.iv.lo.to_bits() == y.iv.lo.to_bits()
                && x.iv.hi.to_bits() == y.iv.hi.to_bits()
                && x.iv.may_be_nan == y.iv.may_be_nan
                && x.iv.may_be_inf == y.iv.may_be_inf
                && x.nonzero == y.nonzero
                && x.min_abs.to_bits() == y.min_abs.to_bits()
        }
        (AbsVal::Bool(x), AbsVal::Bool(y)) => x == y,
        (AbsVal::Aggregate(xs), AbsVal::Aggregate(ys)) => abs_slice_exact_eq(xs, ys),
        _ => false,
    }
}

fn abs_slice_exact_eq(xs: &[AbsVal], ys: &[AbsVal]) -> bool {
    xs.len() == ys.len() && xs.iter().zip(ys).all(|(a, b)| abs_val_exact_eq(a, b))
}

/// Returns `true` iff every concrete value in `narrow` is also enclosed by `wide`
/// (sound abstract subsumption `γ(narrow) ⊆ γ(wide)` for widened call summaries).
fn abs_val_subsumes(wide: &AbsVal, narrow: &AbsVal) -> bool {
    match (wide, narrow) {
        (AbsVal::Scalar(w), AbsVal::Scalar(n)) => {
            if w.iv.may_be_nan
                && w.iv.may_be_inf
                && w.iv.lo == f64::NEG_INFINITY
                && w.iv.hi == f64::INFINITY
                && !w.nonzero
                && w.min_abs == 0.0
            {
                return true;
            }
            if n.iv.may_be_nan && !w.iv.may_be_nan {
                return false;
            }
            if n.iv.may_be_inf && !w.iv.may_be_inf {
                return false;
            }
            if !(w.iv.lo <= n.iv.lo && n.iv.hi <= w.iv.hi) {
                return false;
            }
            if w.nonzero && !n.nonzero {
                return false;
            }
            w.min_abs <= n.min_abs
        }
        (AbsVal::Bool(w), AbsVal::Bool(n)) => *w == AbsBool::Unknown || w == n,
        (AbsVal::Aggregate(ws), AbsVal::Aggregate(ns)) => abs_slice_subsumes(ws, ns),
        _ => false,
    }
}

fn abs_slice_subsumes(wide: &[AbsVal], narrow: &[AbsVal]) -> bool {
    wide.len() == narrow.len() && wide.iter().zip(narrow).all(|(w, n)| abs_val_subsumes(w, n))
}

/// Sound finite-height monotone widening for saturated interprocedural call
/// summaries: widens only lanes where `joined` escapes `prev`, preserving
/// finiteness and non-zero/sign invariants across the first two steps before
/// escalating to `widen_for_type` (`±Inf`) so every callee converges in <= 4
/// evaluations without spuriously injecting `NaN`/`Inf`/`0` into finite callers.
fn widen_call_arg(
    ty: Type,
    prev: &AbsVal,
    joined: &AbsVal,
    step: u8,
    structs: &[StructDef],
) -> AbsVal {
    if abs_val_subsumes(prev, joined) {
        return prev.clone();
    }
    const FINITE_CAP: f64 = 1.0e18;
    let align_scalar = |iv: Interval, b: AbsScalar| -> AbsVal {
        let mut s = AbsScalar::from_interval(iv);
        if s.nonzero && (!b.nonzero || s.min_abs > b.min_abs) {
            if b.nonzero {
                s.min_abs = b.min_abs;
            } else {
                s.nonzero = false;
                s.min_abs = 0.0;
            }
        }
        AbsVal::Scalar(s)
    };
    match (ty, prev, joined) {
        (Type::Int, AbsVal::Scalar(a), AbsVal::Scalar(b)) => {
            let lo = if b.iv.lo < a.iv.lo || !b.iv.is_finite() {
                if b.iv.is_finite() && b.iv.lo >= 1.0 && step == 0 {
                    1.0
                } else if b.iv.is_finite() && b.iv.lo >= 0.0 && step <= 1 {
                    0.0
                } else {
                    f64::from(i32::MIN)
                }
            } else {
                a.iv.lo
            };
            let hi = if b.iv.hi > a.iv.hi || !b.iv.is_finite() {
                if b.iv.is_finite() && b.iv.hi <= -1.0 && step == 0 {
                    -1.0
                } else if b.iv.is_finite() && b.iv.hi <= 0.0 && step <= 1 {
                    0.0
                } else {
                    f64::from(i32::MAX)
                }
            } else {
                a.iv.hi
            };
            align_scalar(Interval::range(lo, hi).clamp_i32(), *b)
        }
        (Type::Long, AbsVal::Scalar(a), AbsVal::Scalar(b)) => {
            let lo = if b.iv.lo < a.iv.lo || !b.iv.is_finite() {
                if b.iv.is_finite() && b.iv.lo >= 1.0 && step == 0 {
                    1.0
                } else if b.iv.is_finite() && b.iv.lo >= 0.0 && step <= 1 {
                    0.0
                } else {
                    i64::MIN as f64
                }
            } else {
                a.iv.lo
            };
            let hi = if b.iv.hi > a.iv.hi || !b.iv.is_finite() {
                if b.iv.is_finite() && b.iv.hi <= -1.0 && step == 0 {
                    -1.0
                } else if b.iv.is_finite() && b.iv.hi <= 0.0 && step <= 1 {
                    0.0
                } else {
                    i64::MAX as f64
                }
            } else {
                a.iv.hi
            };
            align_scalar(Interval::range(lo, hi).clamp_i64(), *b)
        }
        (Type::Float | Type::Double, AbsVal::Scalar(a), AbsVal::Scalar(b)) => {
            if b.iv.may_be_nan {
                return AbsVal::scalar(Interval::top());
            }
            if step >= 2 || !b.iv.is_finite() {
                return widen_for_type(ty, prev, joined, structs);
            }
            let lo = if b.iv.lo < a.iv.lo {
                if b.iv.lo > 0.0 && step == 0 {
                    b.iv.lo
                } else if b.iv.lo >= 0.0 {
                    0.0
                } else if b.iv.lo >= -FINITE_CAP {
                    -FINITE_CAP
                } else {
                    f64::NEG_INFINITY
                }
            } else {
                a.iv.lo
            };
            let hi = if b.iv.hi > a.iv.hi {
                if b.iv.hi < 0.0 && step == 0 {
                    b.iv.hi
                } else if b.iv.hi <= 0.0 {
                    0.0
                } else if b.iv.hi <= FINITE_CAP {
                    FINITE_CAP
                } else {
                    f64::INFINITY
                }
            } else {
                a.iv.hi
            };
            align_scalar(Interval::range(lo, hi), *b)
        }
        (_, AbsVal::Bool(a), AbsVal::Bool(b)) => {
            if a == b {
                AbsVal::Bool(*a)
            } else {
                AbsVal::Bool(AbsBool::Unknown)
            }
        }
        (Type::Vector(s, _), AbsVal::Aggregate(xs), AbsVal::Aggregate(ys))
            if xs.len() == ys.len() =>
        {
            let elem_ty = Type::Scalar(s);
            AbsVal::Aggregate(
                xs.iter()
                    .zip(ys)
                    .map(|(x, y)| widen_call_arg(elem_ty, x, y, step, structs))
                    .collect(),
            )
        }
        (Type::Matrix(s, n), AbsVal::Aggregate(xs), AbsVal::Aggregate(ys))
            if xs.len() == ys.len() =>
        {
            let col_ty = Type::Vector(s, n);
            AbsVal::Aggregate(
                xs.iter()
                    .zip(ys)
                    .map(|(x, y)| widen_call_arg(col_ty, x, y, step, structs))
                    .collect(),
            )
        }
        (Type::Struct(idx), AbsVal::Aggregate(xs), AbsVal::Aggregate(ys))
            if xs.len() == ys.len() =>
        {
            if let Some(def) = structs.get(idx as usize) {
                AbsVal::Aggregate(
                    def.fields
                        .iter()
                        .zip(xs.iter().zip(ys))
                        .map(|(f, (x, y))| widen_call_arg(f.ty, x, y, step, structs))
                        .collect(),
                )
            } else {
                widen_for_type(ty, prev, joined, structs)
            }
        }
        _ => widen_for_type(ty, prev, joined, structs),
    }
}

/// Path-sensitive branch refinement: narrows operand intervals in `env` and
/// relational constraints in `oct` based on the truth (`taken`) of a
/// comparison or `&&`/`||`/`!` conjunction.
fn refine_for_condition(
    cond: ValueId,
    taken: bool,
    ops: &HashMap<ValueId, Op>,
    types: &HashMap<ValueId, Type>,
    env: &mut HashMap<ValueId, AbsVal>,
    oct: &mut Octagon,
) {
    let Some(op) = ops.get(&cond).cloned() else {
        return;
    };
    match op {
        Op::Unary(UnaryOp::Not, inner) => {
            refine_for_condition(inner, !taken, ops, types, env, oct);
        }
        Op::Binary(BinaryOp::And, a, b) if taken => {
            refine_for_condition(a, true, ops, types, env, oct);
            refine_for_condition(b, true, ops, types, env, oct);
        }
        Op::Binary(BinaryOp::Or, a, b) if !taken => {
            refine_for_condition(a, false, ops, types, env, oct);
            refine_for_condition(b, false, ops, types, env, oct);
        }
        Op::Binary(cmp, lhs, rhs) => {
            let eff = if taken {
                cmp
            } else {
                match cmp {
                    BinaryOp::Less => BinaryOp::GreaterEqual,
                    BinaryOp::LessEqual => BinaryOp::Greater,
                    BinaryOp::Greater => BinaryOp::LessEqual,
                    BinaryOp::GreaterEqual => BinaryOp::Less,
                    BinaryOp::Equal => BinaryOp::NotEqual,
                    BinaryOp::NotEqual => BinaryOp::Equal,
                    other => other,
                }
            };
            let lv = env.get(&lhs).map(AbsVal::as_scalar);
            let rv = env.get(&rhs).map(AbsVal::as_scalar);
            let (Some(ls), Some(rs)) = (lv, rv) else {
                return;
            };
            let (li, ri) = (ls.iv, rs.iv);
            let both_i32 =
                types.get(&lhs) == Some(&Type::Int) && types.get(&rhs) == Some(&Type::Int);
            if both_i32 {
                let vl = OctVar::Value(lhs);
                let vr = OctVar::Value(rhs);
                let l_const = (li.is_finite() && li.lo == li.hi).then(|| li.lo.trunc() as i64);
                let r_const = (ri.is_finite() && ri.lo == ri.hi).then(|| ri.lo.trunc() as i64);
                if let Some(k) = r_const
                    && l_const.is_none()
                {
                    // Only track `lhs` in Octagon if already present or participating
                    // in a branch that could interact with relational variables.
                    if oct.contains(vl) {
                        match eff {
                            BinaryOp::Less => oct.add_le(vl, k.saturating_sub(1)),
                            BinaryOp::LessEqual => oct.add_le(vl, k),
                            BinaryOp::Greater => oct.add_ge(vl, k.saturating_add(1)),
                            BinaryOp::GreaterEqual => oct.add_ge(vl, k),
                            BinaryOp::Equal => oct.set_const(vl, k),
                            _ => {}
                        }
                    }
                } else if let Some(k) = l_const
                    && r_const.is_none()
                {
                    if oct.contains(vr) {
                        match eff {
                            BinaryOp::Less => oct.add_ge(vr, k.saturating_add(1)),
                            BinaryOp::LessEqual => oct.add_ge(vr, k),
                            BinaryOp::Greater => oct.add_le(vr, k.saturating_sub(1)),
                            BinaryOp::GreaterEqual => oct.add_le(vr, k),
                            BinaryOp::Equal => oct.set_const(vr, k),
                            _ => {}
                        }
                    }
                } else if l_const.is_none() && r_const.is_none() {
                    seed_oct_from_interval(oct, vl, li);
                    seed_oct_from_interval(oct, vr, ri);
                    match eff {
                        BinaryOp::Less => oct.add_diff_le(vl, vr, -1),
                        BinaryOp::LessEqual => oct.add_diff_le(vl, vr, 0),
                        BinaryOp::Greater => oct.add_diff_le(vr, vl, -1),
                        BinaryOp::GreaterEqual => oct.add_diff_le(vr, vl, 0),
                        BinaryOp::Equal => oct.set_eq_offset(vl, vr, 0),
                        _ => {}
                    }
                }
            }
            let proves_ordered_non_nan = (taken
                && matches!(
                    cmp,
                    BinaryOp::Less
                        | BinaryOp::LessEqual
                        | BinaryOp::Greater
                        | BinaryOp::GreaterEqual
                        | BinaryOp::Equal
                ))
                || (!taken && cmp == BinaryOp::NotEqual);
            let (li, ri) = if li.may_be_nan || ri.may_be_nan {
                if proves_ordered_non_nan {
                    (
                        Interval {
                            may_be_nan: false,
                            ..li
                        },
                        Interval {
                            may_be_nan: false,
                            ..ri
                        },
                    )
                } else {
                    return;
                }
            } else {
                (li, ri)
            };
            let both_int = is_integer_value(lhs, types) && is_integer_value(rhs, types);
            let step = if both_int { 1.0 } else { 0.0 };
            let update_scalar = |prev: AbsScalar,
                                 iv: Interval,
                                 force_nonzero: bool,
                                 min_abs_floor: f64|
             -> AbsVal {
                let mut next = AbsScalar::from_interval(iv);
                if prev.nonzero || force_nonzero {
                    next.nonzero = true;
                    next.min_abs = next.min_abs.max(prev.min_abs).max(min_abs_floor);
                }
                AbsVal::Scalar(next)
            };
            match eff {
                BinaryOp::Greater => {
                    let new_l = li.intersect(Interval::range(ri.eff_lo() + step, f64::INFINITY));
                    let new_r =
                        ri.intersect(Interval::range(f64::NEG_INFINITY, li.eff_hi() - step));
                    let l_nz = ri.eff_lo() >= 0.0;
                    let r_nz = li.eff_hi() <= 0.0;
                    env.insert(
                        lhs,
                        update_scalar(
                            ls,
                            new_l,
                            l_nz,
                            if ri.eff_lo() > 0.0 { ri.eff_lo() } else { 0.0 },
                        ),
                    );
                    env.insert(
                        rhs,
                        update_scalar(
                            rs,
                            new_r,
                            r_nz,
                            if li.eff_hi() < 0.0 { -li.eff_hi() } else { 0.0 },
                        ),
                    );
                    refine_abs_operand(lhs, BinaryOp::Greater, ri, ops, env);
                    refine_abs_operand(rhs, BinaryOp::Less, li, ops, env);
                }
                BinaryOp::GreaterEqual => {
                    let new_l = li.intersect(Interval::range(ri.eff_lo(), f64::INFINITY));
                    let new_r = ri.intersect(Interval::range(f64::NEG_INFINITY, li.eff_hi()));
                    env.insert(lhs, update_scalar(ls, new_l, false, 0.0));
                    env.insert(rhs, update_scalar(rs, new_r, false, 0.0));
                    refine_abs_operand(lhs, BinaryOp::GreaterEqual, ri, ops, env);
                    refine_abs_operand(rhs, BinaryOp::LessEqual, li, ops, env);
                }
                BinaryOp::Less => {
                    let new_l =
                        li.intersect(Interval::range(f64::NEG_INFINITY, ri.eff_hi() - step));
                    let new_r = ri.intersect(Interval::range(li.eff_lo() + step, f64::INFINITY));
                    let l_nz = ri.eff_hi() <= 0.0;
                    let r_nz = li.eff_lo() >= 0.0;
                    env.insert(
                        lhs,
                        update_scalar(
                            ls,
                            new_l,
                            l_nz,
                            if ri.eff_hi() < 0.0 { -ri.eff_hi() } else { 0.0 },
                        ),
                    );
                    env.insert(
                        rhs,
                        update_scalar(
                            rs,
                            new_r,
                            r_nz,
                            if li.eff_lo() > 0.0 { li.eff_lo() } else { 0.0 },
                        ),
                    );
                    refine_abs_operand(lhs, BinaryOp::Less, ri, ops, env);
                    refine_abs_operand(rhs, BinaryOp::Greater, li, ops, env);
                }
                BinaryOp::LessEqual => {
                    let new_l = li.intersect(Interval::range(f64::NEG_INFINITY, ri.eff_hi()));
                    let new_r = ri.intersect(Interval::range(li.eff_lo(), f64::INFINITY));
                    env.insert(lhs, update_scalar(ls, new_l, false, 0.0));
                    env.insert(rhs, update_scalar(rs, new_r, false, 0.0));
                    refine_abs_operand(lhs, BinaryOp::LessEqual, ri, ops, env);
                    refine_abs_operand(rhs, BinaryOp::GreaterEqual, li, ops, env);
                }
                BinaryOp::Equal => {
                    let inter = li.intersect(ri);
                    env.insert(lhs, update_scalar(ls, inter, false, 0.0));
                    env.insert(rhs, update_scalar(rs, inter, false, 0.0));
                }
                BinaryOp::NotEqual => {
                    if ri.is_finite() && ri.lo == 0.0 && ri.hi == 0.0 {
                        let is_int = is_integer_value(lhs, types);
                        env.insert(lhs, AbsVal::Scalar(ls.with_nonzero(is_int)));
                        refine_abs_operand(lhs, BinaryOp::NotEqual, ri, ops, env);
                    }
                    if li.is_finite() && li.lo == 0.0 && li.hi == 0.0 {
                        let is_int = is_integer_value(rhs, types);
                        env.insert(rhs, AbsVal::Scalar(rs.with_nonzero(is_int)));
                        refine_abs_operand(rhs, BinaryOp::NotEqual, li, ops, env);
                    }
                }
                _ => {}
            }
            if both_i32 {
                if oct.contains(OctVar::Value(lhs))
                    && let Some(v) = env.get_mut(&lhs)
                {
                    sync_int_with_octagon(lhs, v, oct);
                }
                if oct.contains(OctVar::Value(rhs))
                    && let Some(v) = env.get_mut(&rhs)
                {
                    sync_int_with_octagon(rhs, v, oct);
                }
            }
        }
        _ => {}
    }
}

/// Sound type-aware widening operator:
/// - `Int` widens to `[i32::MIN, i32::MAX]` (integers have no Inf/NaN).
/// - `Long` widens to `[i64::MIN, i64::MAX]` (finite in f64/f32).
/// - `Float` / `Double` widen growing endpoints directly to `±Inf` (`may_be_inf = true`),
///   preserving stable endpoints, already-converged sibling fields, and `!may_be_nan`.
fn widen_for_type(ty: Type, prev: &AbsVal, joined: &AbsVal, structs: &[StructDef]) -> AbsVal {
    match (ty, prev, joined) {
        (Type::Int, AbsVal::Scalar(a), AbsVal::Scalar(b)) => {
            if a.iv.lo.to_bits() == b.iv.lo.to_bits()
                && a.iv.hi.to_bits() == b.iv.hi.to_bits()
                && a.iv.may_be_nan == b.iv.may_be_nan
                && a.iv.may_be_inf == b.iv.may_be_inf
            {
                return AbsVal::Scalar(*b);
            }
            let lo = if b.iv.lo < a.iv.lo || !b.iv.is_finite() {
                f64::from(i32::MIN)
            } else {
                a.iv.lo
            };
            let hi = if b.iv.hi > a.iv.hi || !b.iv.is_finite() {
                f64::from(i32::MAX)
            } else {
                a.iv.hi
            };
            AbsVal::scalar(Interval::range(lo, hi).clamp_i32())
        }
        (Type::Long, AbsVal::Scalar(a), AbsVal::Scalar(b)) => {
            if a.iv.lo.to_bits() == b.iv.lo.to_bits()
                && a.iv.hi.to_bits() == b.iv.hi.to_bits()
                && a.iv.may_be_nan == b.iv.may_be_nan
                && a.iv.may_be_inf == b.iv.may_be_inf
            {
                return AbsVal::Scalar(*b);
            }
            let lo = if b.iv.lo < a.iv.lo || !b.iv.is_finite() {
                i64::MIN as f64
            } else {
                a.iv.lo
            };
            let hi = if b.iv.hi > a.iv.hi || !b.iv.is_finite() {
                i64::MAX as f64
            } else {
                a.iv.hi
            };
            AbsVal::scalar(Interval::range(lo, hi).clamp_i64())
        }
        (_, AbsVal::Scalar(a), AbsVal::Scalar(b)) => {
            if a.iv.lo.to_bits() == b.iv.lo.to_bits()
                && a.iv.hi.to_bits() == b.iv.hi.to_bits()
                && a.iv.may_be_nan == b.iv.may_be_nan
                && a.iv.may_be_inf == b.iv.may_be_inf
            {
                return AbsVal::Scalar(*b);
            }
            if b.iv.may_be_nan {
                return AbsVal::scalar(Interval::top());
            }
            let lo = if b.iv.lo < a.iv.lo || b.iv.may_be_neg_inf() {
                f64::NEG_INFINITY
            } else {
                a.iv.lo
            };
            let hi = if b.iv.hi > a.iv.hi || b.iv.may_be_pos_inf() {
                f64::INFINITY
            } else {
                a.iv.hi
            };
            AbsVal::scalar(Interval {
                lo,
                hi,
                may_be_nan: false,
                may_be_inf: b.iv.may_be_inf
                    || Interval::exceeds_f32(lo)
                    || Interval::exceeds_f32(hi),
            })
        }
        (_, AbsVal::Bool(a), AbsVal::Bool(b)) => {
            if a == b {
                AbsVal::Bool(*a)
            } else {
                AbsVal::Bool(AbsBool::Unknown)
            }
        }
        (Type::Vector(s, _), AbsVal::Aggregate(xs), AbsVal::Aggregate(ys))
            if xs.len() == ys.len() =>
        {
            let elem_ty = Type::Scalar(s);
            AbsVal::Aggregate(
                xs.iter()
                    .zip(ys)
                    .map(|(x, y)| widen_for_type(elem_ty, x, y, structs))
                    .collect(),
            )
        }
        (Type::Matrix(s, n), AbsVal::Aggregate(xs), AbsVal::Aggregate(ys))
            if xs.len() == ys.len() =>
        {
            let col_ty = Type::Vector(s, n);
            AbsVal::Aggregate(
                xs.iter()
                    .zip(ys)
                    .map(|(x, y)| widen_for_type(col_ty, x, y, structs))
                    .collect(),
            )
        }
        (Type::Struct(idx), AbsVal::Aggregate(xs), AbsVal::Aggregate(ys))
            if xs.len() == ys.len() =>
        {
            if let Some(def) = structs.get(idx as usize) {
                AbsVal::Aggregate(
                    def.fields
                        .iter()
                        .zip(xs.iter().zip(ys))
                        .map(|(f, (x, y))| widen_for_type(f.ty, x, y, structs))
                        .collect(),
                )
            } else {
                joined.clone()
            }
        }
        _ => joined.clone(),
    }
}

/// Conservative type-aware top element when fixed-point iteration exhausts its
/// step budget: integers remain within their exact hardware bit-width, while
/// floating-point scalars fall back to `Interval::top()`.
fn fallback_top_for_type(ty: Type, structs: &[StructDef]) -> AbsVal {
    match ty {
        Type::Bool => AbsVal::Bool(AbsBool::Unknown),
        Type::Int => AbsVal::scalar(Interval::i32_range()),
        Type::Long => AbsVal::scalar(Interval::i64_range()),
        Type::Float | Type::Double => AbsVal::scalar(Interval::top()),
        Type::Vector(s, n) => {
            let elem = fallback_top_for_type(Type::Scalar(s), structs);
            AbsVal::Aggregate(vec![elem; usize::from(n)])
        }
        Type::Matrix(s, n) => {
            let col = fallback_top_for_type(Type::Vector(s, n), structs);
            AbsVal::Aggregate(vec![col; usize::from(n)])
        }
        Type::Struct(idx) => {
            if let Some(def) = structs.get(idx as usize) {
                AbsVal::Aggregate(
                    def.fields
                        .iter()
                        .map(|f| fallback_top_for_type(f.ty, structs))
                        .collect(),
                )
            } else {
                AbsVal::scalar(Interval::top())
            }
        }
    }
}

/// Combines tightest integer `[lo, hi]` bounds known by `oct` and `iv`.
fn oct_and_iv_bounds(oct: &mut Octagon, var: OctVar, iv: Interval) -> (Option<i64>, Option<i64>) {
    let (olo, ohi) = oct.bounds(var);
    let ilo = (iv.is_finite() && iv.lo >= i64::MIN as f64 && iv.lo <= i64::MAX as f64)
        .then(|| iv.lo.ceil() as i64);
    let ihi = (iv.is_finite() && iv.hi >= i64::MIN as f64 && iv.hi <= i64::MAX as f64)
        .then(|| iv.hi.floor() as i64);
    let lo = match (olo, ilo) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let hi = match (ohi, ihi) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    (lo, hi)
}

fn tighten_scalar_int_with_oct(oct: &mut Octagon, id: ValueId, iv: Interval) -> Option<Interval> {
    let var = OctVar::Value(id);
    if !oct.contains(var) {
        return None;
    }
    let (lo, hi) = oct_and_iv_bounds(oct, var, iv);
    match (lo, hi) {
        (Some(l), Some(h)) if l <= h && l >= i64::from(i32::MIN) && h <= i64::from(i32::MAX) => {
            Some(Interval::range(l as f64, h as f64))
        }
        _ => None,
    }
}

fn int_range_for(ty: Type) -> Interval {
    match ty.scalar() {
        Some(Type::Int) => Interval::i32_range(),
        Some(Type::Long) => Interval::i64_range(),
        _ => Interval::any_finite(),
    }
}

/// Proves via exact 128-bit integer interval arithmetic that signed integer
/// `op(x, y)` (`Add`, `Sub`, or `Mul`) cannot overflow the signed machine width.
fn int_binop_no_overflow(op: BinaryOp, is_64: bool, x: Interval, y: Interval) -> bool {
    const SAFE_F64_INT: f64 = 9_007_199_254_740_991.0; // 2^53 - 1
    if !x.is_finite() || !y.is_finite() {
        return false;
    }
    let (in_min, in_max, out_min, out_max) = if is_64 {
        (
            -SAFE_F64_INT,
            SAFE_F64_INT,
            i128::from(i64::MIN),
            i128::from(i64::MAX),
        )
    } else {
        (
            f64::from(i32::MIN),
            f64::from(i32::MAX),
            i128::from(i32::MIN),
            i128::from(i32::MAX),
        )
    };
    if x.lo < in_min || x.hi > in_max || y.lo < in_min || y.hi > in_max {
        return false;
    }
    let xlo = x.lo.floor() as i128;
    let xhi = x.hi.ceil() as i128;
    let ylo = y.lo.floor() as i128;
    let yhi = y.hi.ceil() as i128;
    if xlo > xhi || ylo > yhi {
        return false;
    }
    let (rlo, rhi) = match op {
        BinaryOp::Add => (xlo + ylo, xhi + yhi),
        BinaryOp::Sub => (xlo - yhi, xhi - ylo),
        BinaryOp::Mul => {
            let p1 = xlo * ylo;
            let p2 = xlo * yhi;
            let p3 = xhi * ylo;
            let p4 = xhi * yhi;
            (p1.min(p2).min(p3).min(p4), p1.max(p2).max(p3).max(p4))
        }
        _ => return false,
    };
    rlo >= out_min && rhi <= out_max
}

/// Sound meet (intersection) of two abstract values describing the same pure
/// `Op::Param` or `Op::Arg` slot along one execution path.
fn intersect_abs(a: &AbsVal, b: &AbsVal) -> AbsVal {
    match (a, b) {
        (AbsVal::Scalar(x), AbsVal::Scalar(y)) => {
            let mut s = AbsScalar::from_interval(x.iv.intersect(y.iv));
            if x.nonzero || y.nonzero {
                s.nonzero = true;
                s.min_abs = s.min_abs.max(x.min_abs).max(y.min_abs);
            }
            AbsVal::Scalar(s)
        }
        (AbsVal::Bool(x), AbsVal::Bool(y)) => {
            if *x == AbsBool::Unknown {
                AbsVal::Bool(*y)
            } else {
                AbsVal::Bool(*x)
            }
        }
        (AbsVal::Aggregate(xs), AbsVal::Aggregate(ys)) if xs.len() == ys.len() => {
            AbsVal::Aggregate(
                xs.iter()
                    .zip(ys)
                    .map(|(x, y)| intersect_abs(x, y))
                    .collect(),
            )
        }
        _ => a.clone(),
    }
}
