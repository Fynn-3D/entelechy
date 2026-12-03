//! Bounded dense/sparse value-id tables and typed CSE keys for the optimizer.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::{BinaryOp, Instruction, Intrinsic, Op, Step, Type, UnaryOp, Value, ValueId};

use super::size;

/// Hard ceiling on inline dense-table length so optimizer scratch memory stays
/// strictly proportional to instruction count and bounded even for huge bodies.
pub(super) const MAX_DENSE_IDS: usize = 1 << 16;

/// Bounded dense-table capacity sized strictly from instruction count, never
/// from raw [`ValueId`] magnitudes (callers such as `--round-apart` allocate
/// temporary IDs downward from `u32::MAX` before calling [`super::renumbered`]).
#[inline]
pub(super) fn dense_cap(body: &[Instruction]) -> usize {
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
pub(super) struct IdMap {
    pub(super) dense: Vec<u32>,
    sparse: HashMap<u32, u32>,
}

impl IdMap {
    pub(super) fn new(dense_cap: usize) -> Self {
        Self {
            dense: vec![u32::MAX; dense_cap.min(MAX_DENSE_IDS)],
            sparse: HashMap::new(),
        }
    }

    #[inline]
    pub(super) fn get(&self, key: u32) -> Option<u32> {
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
    pub(super) fn insert(&mut self, key: u32, value: u32) {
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

    pub(super) fn into_btree_map(self) -> BTreeMap<u32, u32> {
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
pub(super) struct IdSet {
    pub(super) dense: Vec<bool>,
    sparse: HashSet<u32>,
}

impl IdSet {
    pub(super) fn new(dense_cap: usize) -> Self {
        Self {
            dense: vec![false; dense_cap.min(MAX_DENSE_IDS)],
            sparse: HashSet::new(),
        }
    }

    #[inline]
    pub(super) fn contains(&self, key: u32) -> bool {
        if let Some(&present) = self.dense.get(key as usize) {
            present
        } else {
            self.sparse.contains(&key)
        }
    }

    #[inline]
    pub(super) fn insert(&mut self, key: u32) {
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
pub(super) struct IdDefs {
    pub(super) dense: Vec<Option<(Type, Option<Op>)>>,
    sparse: HashMap<u32, (Type, Option<Op>)>,
}

impl IdDefs {
    pub(super) fn new(dense_cap: usize) -> Self {
        Self {
            dense: vec![None; dense_cap.min(MAX_DENSE_IDS)],
            sparse: HashMap::new(),
        }
    }

    #[inline]
    pub(super) fn get(&self, key: u32) -> Option<&(Type, Option<Op>)> {
        if let Some(slot) = self.dense.get(key as usize) {
            slot.as_ref()
        } else {
            self.sparse.get(&key)
        }
    }

    #[inline]
    pub(super) fn insert(&mut self, key: u32, value: (Type, Option<Op>)) {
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
pub(super) enum InlineIds {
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
pub(super) enum ConstKey {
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
pub(super) struct CseKey(pub(super) Type, pub(super) CseOp);

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) enum CseOp {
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
    pub(super) fn of(op: &Op, loop_depth: u32, index_depth: u32) -> Option<Self> {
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
