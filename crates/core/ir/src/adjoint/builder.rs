//! SSA IR construction, type algebra, fixed-point `IVec4` gradient limbs,
//! and pre-order `ValueId` renumbering for reverse-mode automatic
//! differentiation.

use std::collections::HashMap;

use entelechy_abi::{Scalar, Shape, Type, Value};

use crate::{
    BinaryOp, Block, Field, Function, Instruction, Intrinsic, Op, Step, StructDef, UnaryOp,
    ValueId, elements_of, part_at, template, words,
};

/// Power-of-two scale of the top `IVec4` fixed-point limb (`2^6 = 64.0`).
const LIMB0_SCALE: f32 = 64.0;
/// Inverse of [`LIMB0_SCALE`] (`2^-6`).
const LIMB0_INV: f32 = 1.0 / 64.0;
/// Power-of-two radix between consecutive `IVec4` limbs (`2^12 = 4096.0`).
const LIMB_RADIX: f32 = 4096.0;
/// Scale of limb 1 (`2^-6`).
const LIMB1_UNIT: f32 = 1.0 / 64.0;
/// Scale of limb 2 (`2^-18`).
const LIMB2_UNIT: f32 = 1.0 / 262_144.0;
/// Scale of limb 3 (`2^-30`).
const LIMB3_UNIT: f32 = 1.0 / 1_073_741_824.0;
/// Clamp bound on limb 0 to keep `i32` atomic sums well inside `±2^31`.
const LIMB0_CLAMP: f32 = 1_048_576.0;

/// Whether `ty` holds at least one differentiable floating-point scalar
/// (`Float` or `Double`).
pub(crate) fn is_diff(structs: &[StructDef], ty: Type) -> bool {
    match ty {
        Type::Scalar(Scalar::Float | Scalar::Double)
        | Type::Vector(Scalar::Float | Scalar::Double, _)
        | Type::Matrix(Scalar::Float | Scalar::Double, _) => true,
        Type::Struct(index) => structs
            .get(index as usize)
            .is_some_and(|def| def.fields.iter().any(|f| is_diff(structs, f.ty))),
        _ => false,
    }
}

/// Number of differentiable floating-point scalar leaves in `ty` (in flattened
/// field/lane/column order).
pub(crate) fn float_words(structs: &[StructDef], ty: Type) -> usize {
    match ty {
        Type::Scalar(Scalar::Float | Scalar::Double) => 1,
        Type::Vector(Scalar::Float | Scalar::Double, n) => usize::from(n),
        Type::Matrix(Scalar::Float | Scalar::Double, n) => usize::from(n) * usize::from(n),
        Type::Struct(index) => structs.get(index as usize).map_or(0, |def| {
            def.fields.iter().map(|f| float_words(structs, f.ty)).sum()
        }),
        _ => 0,
    }
}

/// Flattened float-word offset and leaf type of each differentiable scalar
/// leaf inside `ty`, together with the static path of `Extract` indices from
/// the root value.
pub(crate) fn collect_float_leaves(
    structs: &[StructDef],
    ty: Type,
    prefix: &mut Vec<u32>,
    offset: &mut usize,
    out: &mut Vec<(Vec<u32>, usize, Type)>,
) {
    match ty {
        Type::Scalar(Scalar::Float | Scalar::Double) => {
            out.push((prefix.clone(), *offset, ty));
            *offset += 1;
        }
        Type::Vector(s @ (Scalar::Float | Scalar::Double), n) => {
            for lane in 0..u32::from(n) {
                prefix.push(lane);
                out.push((prefix.clone(), *offset, Type::Scalar(s)));
                prefix.pop();
                *offset += 1;
            }
        }
        Type::Matrix(s @ (Scalar::Float | Scalar::Double), n) => {
            for col in 0..u32::from(n) {
                prefix.push(col);
                for row in 0..u32::from(n) {
                    prefix.push(row);
                    out.push((prefix.clone(), *offset, Type::Scalar(s)));
                    prefix.pop();
                    *offset += 1;
                }
                prefix.pop();
            }
        }
        Type::Struct(index) => {
            let fields: Vec<Type> = structs[index as usize]
                .fields
                .iter()
                .map(|f| f.ty)
                .collect();
            for (k, fty) in fields.into_iter().enumerate() {
                prefix.push(k as u32);
                collect_float_leaves(structs, fty, prefix, offset, out);
                prefix.pop();
            }
        }
        _ => {}
    }
}

/// SSA builder for adjoint IR synthesis.
pub(crate) struct IrBuilder {
    /// Struct definitions owned by the module being synthesized.
    pub structs: Vec<StructDef>,
    /// Next fresh temporary [`ValueId`]; normalized to strict pre-order by
    /// [`renumber_function`] before validation.
    next_id: u32,
    /// Type of every value created so far.
    types: HashMap<u32, Type>,
}

impl IrBuilder {
    /// Starts a builder inheriting `structs` from the forward module.
    pub(crate) fn new(structs: Vec<StructDef>) -> Self {
        Self {
            structs,
            next_id: 0,
            types: HashMap::new(),
        }
    }

    /// Type of a previously emitted value.
    pub(crate) fn ty(&self, id: ValueId) -> Type {
        self.types[&id.0]
    }

    /// Appends one instruction to `out` and returns its fresh [`ValueId`].
    pub(crate) fn push(&mut self, out: &mut Vec<Instruction>, ty: Type, op: Op) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id += 1;
        self.types.insert(id.0, ty);
        out.push(Instruction { id, ty, op });
        id
    }

    /// Interns a named record struct, returning its [`Type::Struct`] handle.
    pub(crate) fn intern_record(&mut self, name: &str, fields: Vec<Field>) -> Type {
        if let Some(pos) = self
            .structs
            .iter()
            .position(|s| s.element.is_none() && s.fields == fields)
        {
            return Type::Struct(pos as u32);
        }
        let idx = self.structs.len() as u32;
        self.structs.push(StructDef::record(name, fields));
        Type::Struct(idx)
    }

    /// Interns a fixed-length array struct `[element; count]`.
    pub(crate) fn intern_array(&mut self, element: Type, count: u32) -> Type {
        if let Some(pos) = self
            .structs
            .iter()
            .position(|s| s.element == Some(element) && s.fields.len() == count as usize)
        {
            return Type::Struct(pos as u32);
        }
        let elem_name = crate::type_name(element, &self.structs);
        let idx = self.structs.len() as u32;
        self.structs
            .push(StructDef::array(element, &elem_name, count));
        Type::Struct(idx)
    }

    /// Emits a zero value of any type (`Op::Const` for scalars/vectors/matrices,
    /// `Op::Construct` or `Op::Each` for structs and arrays since IR forbids
    /// constant records).
    pub(crate) fn zero(&mut self, out: &mut Vec<Instruction>, ty: Type) -> ValueId {
        match ty {
            Type::Struct(idx) => {
                let def = self.structs[idx as usize].clone();
                if let Some(elem) = def.element
                    && def.fields.len() > 8
                {
                    let mut body = Vec::new();
                    let z = self.zero(&mut body, elem);
                    return self.push(
                        out,
                        ty,
                        Op::Each {
                            count: def.fields.len() as u32,
                            body: Block { body, result: z },
                        },
                    );
                }
                let parts: Vec<ValueId> = def.fields.iter().map(|f| self.zero(out, f.ty)).collect();
                self.push(out, ty, Op::Construct(parts))
            }
            _ => {
                let v = template(ty, &self.structs);
                self.push(out, ty, Op::Const(v))
            }
        }
    }

    /// Emits a `Float` constant.
    pub(crate) fn f32(&mut self, out: &mut Vec<Instruction>, v: f32) -> ValueId {
        self.push(out, Type::Float, Op::Const(Value::Float(v)))
    }

    /// Emits a `Double` constant.
    pub(crate) fn f64(&mut self, out: &mut Vec<Instruction>, v: f64) -> ValueId {
        self.push(out, Type::Double, Op::Const(Value::Double(v)))
    }

    /// Emits a float or double constant matching scalar kind `scalar`.
    pub(crate) fn float_like(
        &mut self,
        out: &mut Vec<Instruction>,
        scalar: Type,
        v: f64,
    ) -> ValueId {
        match scalar {
            Type::Double => self.f64(out, v),
            _ => self.f32(out, v as f32),
        }
    }

    /// Emits an `Int` constant.
    pub(crate) fn i32(&mut self, out: &mut Vec<Instruction>, v: i32) -> ValueId {
        self.push(out, Type::Int, Op::Const(Value::Int(v)))
    }

    /// Unary negation of any differentiable type.
    pub(crate) fn neg(&mut self, out: &mut Vec<Instruction>, ty: Type, a: ValueId) -> ValueId {
        match ty {
            Type::Scalar(Scalar::Float | Scalar::Double)
            | Type::Vector(Scalar::Float | Scalar::Double, _) => {
                self.push(out, ty, Op::Unary(UnaryOp::Neg, a))
            }
            Type::Matrix(s @ (Scalar::Float | Scalar::Double), _) => {
                let minus_one = self.float_like(out, Type::Scalar(s), -1.0);
                self.push(out, ty, Op::Binary(BinaryOp::Mul, a, minus_one))
            }
            Type::Struct(idx) => {
                let def = self.structs[idx as usize].clone();
                if let Some(elem) = def.element
                    && def.fields.len() > 8
                {
                    let mut body = Vec::new();
                    let i = self.push(&mut body, Type::Int, Op::Index);
                    let item = self.push(&mut body, elem, Op::Subscript(a, i));
                    let negated = self.neg(&mut body, elem, item);
                    return self.push(
                        out,
                        ty,
                        Op::Each {
                            count: def.fields.len() as u32,
                            body: Block {
                                body,
                                result: negated,
                            },
                        },
                    );
                }
                let mut parts = Vec::with_capacity(def.fields.len());
                for (k, field) in def.fields.iter().enumerate() {
                    if is_diff(&self.structs, field.ty) {
                        let part = self.push(out, field.ty, Op::Extract(a, k as u32));
                        parts.push(self.neg(out, field.ty, part));
                    } else {
                        parts.push(self.zero(out, field.ty));
                    }
                }
                self.push(out, ty, Op::Construct(parts))
            }
            _ => self.zero(out, ty),
        }
    }

    /// Componentwise addition of two tangent values of identical type `ty`.
    pub(crate) fn add(
        &mut self,
        out: &mut Vec<Instruction>,
        ty: Type,
        a: ValueId,
        b: ValueId,
    ) -> ValueId {
        match ty {
            Type::Scalar(Scalar::Float | Scalar::Double)
            | Type::Vector(Scalar::Float | Scalar::Double, _)
            | Type::Matrix(Scalar::Float | Scalar::Double, _) => {
                self.push(out, ty, Op::Binary(BinaryOp::Add, a, b))
            }
            Type::Struct(idx) => {
                let def = self.structs[idx as usize].clone();
                if let Some(elem) = def.element
                    && def.fields.len() > 8
                {
                    let mut body = Vec::new();
                    let i = self.push(&mut body, Type::Int, Op::Index);
                    let ea = self.push(&mut body, elem, Op::Subscript(a, i));
                    let eb = self.push(&mut body, elem, Op::Subscript(b, i));
                    let sum = self.add(&mut body, elem, ea, eb);
                    return self.push(
                        out,
                        ty,
                        Op::Each {
                            count: def.fields.len() as u32,
                            body: Block { body, result: sum },
                        },
                    );
                }
                let mut parts = Vec::with_capacity(def.fields.len());
                for (k, field) in def.fields.iter().enumerate() {
                    if is_diff(&self.structs, field.ty) {
                        let fa = self.push(out, field.ty, Op::Extract(a, k as u32));
                        let fb = self.push(out, field.ty, Op::Extract(b, k as u32));
                        parts.push(self.add(out, field.ty, fa, fb));
                    } else {
                        parts.push(self.zero(out, field.ty));
                    }
                }
                self.push(out, ty, Op::Construct(parts))
            }
            _ => self.zero(out, ty),
        }
    }

    /// Componentwise binary op (with valid IR typing).
    pub(crate) fn bin(
        &mut self,
        out: &mut Vec<Instruction>,
        op: BinaryOp,
        a: ValueId,
        b: ValueId,
    ) -> ValueId {
        let ty = op
            .result_type(self.ty(a), self.ty(b))
            .expect("well-typed adjoint binary op");
        self.push(out, ty, Op::Binary(op, a, b))
    }

    /// Intrinsic call (with valid IR typing).
    pub(crate) fn intr(
        &mut self,
        out: &mut Vec<Instruction>,
        intr: Intrinsic,
        args: Vec<ValueId>,
    ) -> ValueId {
        let arg_tys: Vec<Type> = args.iter().map(|&id| self.ty(id)).collect();
        let ty = intr
            .result_type(&arg_tys)
            .expect("well-typed adjoint intrinsic");
        self.push(out, ty, Op::Intrinsic(intr, args))
    }

    /// Scalar-condition selection `if cond { t } else { f }`.
    pub(crate) fn select(
        &mut self,
        out: &mut Vec<Instruction>,
        cond: ValueId,
        t: ValueId,
        f: ValueId,
    ) -> ValueId {
        let ty = self.ty(t);
        self.push(
            out,
            ty,
            Op::If {
                condition: cond,
                then: Block {
                    body: Vec::new(),
                    result: t,
                },
                otherwise: Block {
                    body: Vec::new(),
                    result: f,
                },
            },
        )
    }

    /// Reduces a broadcast gradient (`VecN` or `MatN`) down to `target_ty`
    /// (summing lanes or matrix entries when `target_ty` is scalar).
    pub(crate) fn reduce_to_type(
        &mut self,
        out: &mut Vec<Instruction>,
        grad: ValueId,
        target_ty: Type,
    ) -> ValueId {
        let gty = self.ty(grad);
        if gty == target_ty {
            return grad;
        }
        match (gty, target_ty) {
            (Type::Vector(s, n), Type::Scalar(ts)) if s == ts => {
                let mut acc = self.push(out, target_ty, Op::Extract(grad, 0));
                for lane in 1..u32::from(n) {
                    let v = self.push(out, target_ty, Op::Extract(grad, lane));
                    acc = self.bin(out, BinaryOp::Add, acc, v);
                }
                acc
            }
            (Type::Matrix(s, n), Type::Scalar(ts)) if s == ts => {
                let col_ty = Type::Vector(s, n);
                let mut acc: Option<ValueId> = None;
                for col in 0..u32::from(n) {
                    let c = self.push(out, col_ty, Op::Extract(grad, col));
                    let col_sum = self.reduce_to_type(out, c, target_ty);
                    acc = Some(match acc {
                        None => col_sum,
                        Some(prev) => self.bin(out, BinaryOp::Add, prev, col_sum),
                    });
                }
                acc.unwrap()
            }
            _ => grad,
        }
    }

    /// Elementwise sum of `a * b` for two same-shaped matrices (`MatN`),
    /// returning a scalar `Float` or `Double`.
    pub(crate) fn matrix_inner_product(
        &mut self,
        out: &mut Vec<Instruction>,
        a: ValueId,
        b: ValueId,
    ) -> ValueId {
        let Type::Matrix(s, n) = self.ty(a) else {
            panic!("matrix_inner_product expects matrix");
        };
        let col_ty = Type::Vector(s, n);
        let scalar_ty = Type::Scalar(s);
        let mut acc: Option<ValueId> = None;
        for col in 0..u32::from(n) {
            let ca = self.push(out, col_ty, Op::Extract(a, col));
            let cb = self.push(out, col_ty, Op::Extract(b, col));
            let prod = self.bin(out, BinaryOp::Mul, ca, cb);
            let sum = self.reduce_to_type(out, prod, scalar_ty);
            acc = Some(match acc {
                None => sum,
                Some(prev) => self.bin(out, BinaryOp::Add, prev, sum),
            });
        }
        acc.unwrap()
    }

    /// Applies a scalar-level differentiation closure lane-by-lane to a
    /// scalar or float vector `ty`, reconstructing the vector automatically.
    pub(crate) fn map_lanes(
        &mut self,
        out: &mut Vec<Instruction>,
        ty: Type,
        inputs: &[ValueId],
        mut f: impl FnMut(&mut Self, &mut Vec<Instruction>, Type, &[ValueId]) -> ValueId,
    ) -> ValueId {
        match ty {
            Type::Scalar(_) => f(self, out, ty, inputs),
            Type::Vector(s, n) => {
                let scalar_ty = Type::Scalar(s);
                let mut lanes = Vec::with_capacity(usize::from(n));
                for lane in 0..u32::from(n) {
                    let lane_args: Vec<ValueId> = inputs
                        .iter()
                        .map(|&v| match self.ty(v) {
                            Type::Vector(vs, _) => {
                                self.push(out, Type::Scalar(vs), Op::Extract(v, lane))
                            }
                            _ => v,
                        })
                        .collect();
                    lanes.push(f(self, out, scalar_ty, &lane_args));
                }
                self.push(out, ty, Op::Construct(lanes))
            }
            _ => panic!("map_lanes expects scalar or vector, got {ty}"),
        }
    }

    /// Builds a value of `container_ty` with `val` placed at static slot
    /// `slot` and zero everywhere else.
    pub(crate) fn one_hot_extract(
        &mut self,
        out: &mut Vec<Instruction>,
        container_ty: Type,
        slot: u32,
        val: ValueId,
    ) -> ValueId {
        match container_ty {
            Type::Vector(s, n) => {
                let scalar = Type::Scalar(s);
                let z = self.zero(out, scalar);
                let parts = (0..u32::from(n))
                    .map(|k| if k == slot { val } else { z })
                    .collect();
                self.push(out, container_ty, Op::Construct(parts))
            }
            Type::Matrix(s, n) => {
                let col_ty = Type::Vector(s, n);
                let z = self.zero(out, col_ty);
                let parts = (0..u32::from(n))
                    .map(|k| if k == slot { val } else { z })
                    .collect();
                self.push(out, container_ty, Op::Construct(parts))
            }
            Type::Struct(idx) => {
                let def = self.structs[idx as usize].clone();
                if def.element.is_some() && def.fields.len() > 8 {
                    let slot_i = self.i32(out, slot as i32);
                    return self.one_hot_subscript(out, container_ty, slot_i, val);
                }
                let parts = def
                    .fields
                    .iter()
                    .enumerate()
                    .map(|(k, f)| {
                        if k as u32 == slot {
                            val
                        } else {
                            self.zero(out, f.ty)
                        }
                    })
                    .collect();
                self.push(out, container_ty, Op::Construct(parts))
            }
            _ => val,
        }
    }

    /// Builds a value of `container_ty` with `val` at clamped runtime index
    /// `idx` and zero everywhere else.
    pub(crate) fn one_hot_subscript(
        &mut self,
        out: &mut Vec<Instruction>,
        container_ty: Type,
        idx: ValueId,
        val: ValueId,
    ) -> ValueId {
        let (elem_ty, count, _) =
            elements_of(&self.structs, container_ty).expect("subscriptable container");
        let zero_i = self.i32(out, 0);
        let max_i = self.i32(out, count as i32 - 1);
        let clamped = self.intr(out, Intrinsic::Clamp, vec![idx, zero_i, max_i]);
        match container_ty {
            Type::Struct(_) if count > 8 => {
                let mut body = Vec::new();
                let i = self.push(&mut body, Type::Int, Op::Index);
                let eq = self.bin(&mut body, BinaryOp::Equal, i, clamped);
                let z = self.zero(&mut body, elem_ty);
                let pick = self.select(&mut body, eq, val, z);
                self.push(
                    out,
                    container_ty,
                    Op::Each {
                        count: count as u32,
                        body: Block { body, result: pick },
                    },
                )
            }
            _ => {
                let z = self.zero(out, elem_ty);
                let parts = (0..count as i32)
                    .map(|k| {
                        let ki = self.i32(out, k);
                        let eq = self.bin(out, BinaryOp::Equal, clamped, ki);
                        self.select(out, eq, val, z)
                    })
                    .collect();
                self.push(out, container_ty, Op::Construct(parts))
            }
        }
    }

    /// Computes a clamped linear element index `0..count-1` for `Op::At` on
    /// input port `port_idx` (whose shape is `shape`).
    pub(crate) fn clamp_linear_address(
        &mut self,
        out: &mut Vec<Instruction>,
        port_idx: u32,
        shape: Shape,
        address: ValueId,
    ) -> ValueId {
        let zero_i = self.i32(out, 0);
        let one_i = self.i32(out, 1);
        match shape {
            Shape::Rows => {
                let len = self.push(out, Type::Int, Op::Count(port_idx));
                let last = self.bin(out, BinaryOp::Sub, len, one_i);
                let hi = self.intr(out, Intrinsic::Max, vec![last, zero_i]);
                let raw = match self.ty(address) {
                    Type::Int => address,
                    _ => {
                        let fl = self.intr(out, Intrinsic::Floor, vec![address]);
                        self.intr(out, Intrinsic::ToInt, vec![fl])
                    }
                };
                self.intr(out, Intrinsic::Clamp, vec![raw, zero_i, hi])
            }
            Shape::Grid => {
                let sz = self.push(out, Type::Vec2, Op::Size(port_idx));
                let wf = self.push(out, Type::Float, Op::Extract(sz, 0));
                let hf = self.push(out, Type::Float, Op::Extract(sz, 1));
                let w = self.intr(out, Intrinsic::ToInt, vec![wf]);
                let h = self.intr(out, Intrinsic::ToInt, vec![hf]);
                let w_hi = self.bin(out, BinaryOp::Sub, w, one_i);
                let h_hi = self.bin(out, BinaryOp::Sub, h, one_i);
                let w_hi = self.intr(out, Intrinsic::Max, vec![w_hi, zero_i]);
                let h_hi = self.intr(out, Intrinsic::Max, vec![h_hi, zero_i]);
                let (rx, ry) = match self.ty(address) {
                    Type::IVec2 => (
                        self.push(out, Type::Int, Op::Extract(address, 0)),
                        self.push(out, Type::Int, Op::Extract(address, 1)),
                    ),
                    _ => {
                        let fl = self.intr(out, Intrinsic::Floor, vec![address]);
                        let ix = self.push(out, Type::Float, Op::Extract(fl, 0));
                        let iy = self.push(out, Type::Float, Op::Extract(fl, 1));
                        (
                            self.intr(out, Intrinsic::ToInt, vec![ix]),
                            self.intr(out, Intrinsic::ToInt, vec![iy]),
                        )
                    }
                };
                let cx = self.intr(out, Intrinsic::Clamp, vec![rx, zero_i, w_hi]);
                let cy = self.intr(out, Intrinsic::Clamp, vec![ry, zero_i, h_hi]);
                let row = self.bin(out, BinaryOp::Mul, cy, w);
                self.bin(out, BinaryOp::Add, row, cx)
            }
            Shape::Volume => {
                let sz = self.push(out, Type::Vec3, Op::Size(port_idx));
                let wf = self.push(out, Type::Float, Op::Extract(sz, 0));
                let hf = self.push(out, Type::Float, Op::Extract(sz, 1));
                let df = self.push(out, Type::Float, Op::Extract(sz, 2));
                let w = self.intr(out, Intrinsic::ToInt, vec![wf]);
                let h = self.intr(out, Intrinsic::ToInt, vec![hf]);
                let d = self.intr(out, Intrinsic::ToInt, vec![df]);
                let w_hi = self.bin(out, BinaryOp::Sub, w, one_i);
                let h_hi = self.bin(out, BinaryOp::Sub, h, one_i);
                let d_hi = self.bin(out, BinaryOp::Sub, d, one_i);
                let w_hi = self.intr(out, Intrinsic::Max, vec![w_hi, zero_i]);
                let h_hi = self.intr(out, Intrinsic::Max, vec![h_hi, zero_i]);
                let d_hi = self.intr(out, Intrinsic::Max, vec![d_hi, zero_i]);
                let (rx, ry, rz) = match self.ty(address) {
                    Type::IVec3 => (
                        self.push(out, Type::Int, Op::Extract(address, 0)),
                        self.push(out, Type::Int, Op::Extract(address, 1)),
                        self.push(out, Type::Int, Op::Extract(address, 2)),
                    ),
                    _ => {
                        let fl = self.intr(out, Intrinsic::Floor, vec![address]);
                        let ix = self.push(out, Type::Float, Op::Extract(fl, 0));
                        let iy = self.push(out, Type::Float, Op::Extract(fl, 1));
                        let iz = self.push(out, Type::Float, Op::Extract(fl, 2));
                        (
                            self.intr(out, Intrinsic::ToInt, vec![ix]),
                            self.intr(out, Intrinsic::ToInt, vec![iy]),
                            self.intr(out, Intrinsic::ToInt, vec![iz]),
                        )
                    }
                };
                let cx = self.intr(out, Intrinsic::Clamp, vec![rx, zero_i, w_hi]);
                let cy = self.intr(out, Intrinsic::Clamp, vec![ry, zero_i, h_hi]);
                let cz = self.intr(out, Intrinsic::Clamp, vec![rz, zero_i, d_hi]);
                let z_slice = self.bin(out, BinaryOp::Mul, cz, h);
                let yz = self.bin(out, BinaryOp::Add, z_slice, cy);
                let row = self.bin(out, BinaryOp::Mul, yz, w);
                self.bin(out, BinaryOp::Add, row, cx)
            }
        }
    }

    /// Emits a `Float`/`Double` gradient scalar into `slot` of the `Rows<IVec4>`
    /// power-of-two fixed-point accumulator using `Op::Emit`.
    pub(crate) fn emit_scalar_fixed_point(
        &mut self,
        out: &mut Vec<Instruction>,
        slot: ValueId,
        dg: ValueId,
        pair_ty: Type,
    ) {
        let g = match self.ty(dg) {
            Type::Double => self.intr(out, Intrinsic::ToFloat, vec![dg]),
            _ => dg,
        };
        let zero_f = self.f32(out, 0.0);
        let nonzero = self.bin(out, BinaryOp::NotEqual, g, zero_f);

        let mut then_body = Vec::new();
        let inv0 = self.f32(&mut then_body, LIMB0_INV);
        let scale0 = self.f32(&mut then_body, LIMB0_SCALE);
        let radix = self.f32(&mut then_body, LIMB_RADIX);
        let clamp_lo = self.f32(&mut then_body, -LIMB0_CLAMP);
        let clamp_hi = self.f32(&mut then_body, LIMB0_CLAMP);

        // Limb 0 (unit = 2^6 = 64.0)
        let q0_raw = self.bin(&mut then_body, BinaryOp::Mul, g, inv0);
        let q0_clamped = self.intr(
            &mut then_body,
            Intrinsic::Clamp,
            vec![q0_raw, clamp_lo, clamp_hi],
        );
        let q0_tr = self.intr(&mut then_body, Intrinsic::Trunc, vec![q0_clamped]);
        let l0 = self.intr(&mut then_body, Intrinsic::ToInt, vec![q0_tr]);
        let l0_f = self.intr(&mut then_body, Intrinsic::ToFloat, vec![l0]);
        let l0_val = self.bin(&mut then_body, BinaryOp::Mul, l0_f, scale0);
        let r1 = self.bin(&mut then_body, BinaryOp::Sub, g, l0_val);

        // Limb 1 (unit = 2^-6 = 1/64)
        let r1_s = self.bin(&mut then_body, BinaryOp::Mul, r1, scale0);
        let r1_c = self.intr(
            &mut then_body,
            Intrinsic::Clamp,
            vec![r1_s, clamp_lo, clamp_hi],
        );
        let q1_tr = self.intr(&mut then_body, Intrinsic::Trunc, vec![r1_c]);
        let l1 = self.intr(&mut then_body, Intrinsic::ToInt, vec![q1_tr]);
        let l1_f = self.intr(&mut then_body, Intrinsic::ToFloat, vec![l1]);
        let r2 = self.bin(&mut then_body, BinaryOp::Sub, r1_s, l1_f);

        // Limb 2 (unit = 2^-18 = 2^-6 * 2^-12)
        let r2_s = self.bin(&mut then_body, BinaryOp::Mul, r2, radix);
        let r2_c = self.intr(
            &mut then_body,
            Intrinsic::Clamp,
            vec![r2_s, clamp_lo, clamp_hi],
        );
        let q2_tr = self.intr(&mut then_body, Intrinsic::Trunc, vec![r2_c]);
        let l2 = self.intr(&mut then_body, Intrinsic::ToInt, vec![q2_tr]);
        let l2_f = self.intr(&mut then_body, Intrinsic::ToFloat, vec![l2]);
        let r3 = self.bin(&mut then_body, BinaryOp::Sub, r2_s, l2_f);

        // Limb 3 (unit = 2^-30 = 2^-18 * 2^-12)
        let r3_s = self.bin(&mut then_body, BinaryOp::Mul, r3, radix);
        let r3_c = self.intr(
            &mut then_body,
            Intrinsic::Clamp,
            vec![r3_s, clamp_lo, clamp_hi],
        );
        let q3_rd = self.intr(&mut then_body, Intrinsic::Round, vec![r3_c]);
        let l3 = self.intr(&mut then_body, Intrinsic::ToInt, vec![q3_rd]);

        let limbs = self.push(
            &mut then_body,
            Type::IVec4,
            Op::Construct(vec![l0, l1, l2, l3]),
        );
        let pair = self.push(&mut then_body, pair_ty, Op::Construct(vec![slot, limbs]));
        let _ = self.push(&mut then_body, pair_ty, Op::Emit(pair));
        let done_t = self.i32(&mut then_body, 0);

        let mut else_body = Vec::new();
        let done_f = self.i32(&mut else_body, 0);

        let _ = self.push(
            out,
            Type::Int,
            Op::If {
                condition: nonzero,
                then: Block {
                    body: then_body,
                    result: done_t,
                },
                otherwise: Block {
                    body: else_body,
                    result: done_f,
                },
            },
        );
    }

    /// Emits all differentiable scalar leaves of `dg` into the `Rows<IVec4>`
    /// accumulator starting at `base_slot` (`elem_idx * elem_float_words +
    /// sub_offset`).
    pub(crate) fn emit_value_fixed_point(
        &mut self,
        out: &mut Vec<Instruction>,
        base_slot: ValueId,
        dg: ValueId,
        pair_ty: Type,
    ) {
        let ty = self.ty(dg);
        let mut leaves = Vec::new();
        let mut prefix = Vec::new();
        let mut off = 0usize;
        collect_float_leaves(&self.structs, ty, &mut prefix, &mut off, &mut leaves);
        for (path, leaf_off, _) in leaves {
            let mut cur = dg;
            let mut cur_ty = ty;
            for step in path {
                cur_ty = part_at(&self.structs, cur_ty, step as usize)
                    .expect("valid leaf extract")
                    .1;
                cur = self.push(out, cur_ty, Op::Extract(cur, step));
            }
            let slot = if leaf_off == 0 {
                base_slot
            } else {
                let off_i = self.i32(out, leaf_off as i32);
                self.bin(out, BinaryOp::Add, base_slot, off_i)
            };
            self.emit_scalar_fixed_point(out, slot, cur, pair_ty);
        }
    }

    /// Reconstructs one scalar `Float` (or `Double`) from `at(acc_input, slot)`.
    pub(crate) fn reconstruct_scalar_fixed_point(
        &mut self,
        out: &mut Vec<Instruction>,
        acc_input: u32,
        slot: ValueId,
        scalar_ty: Type,
    ) -> ValueId {
        let acc = self.push(out, Type::IVec4, Op::At(acc_input, slot));
        let i0 = self.push(out, Type::Int, Op::Extract(acc, 0));
        let i1 = self.push(out, Type::Int, Op::Extract(acc, 1));
        let i2 = self.push(out, Type::Int, Op::Extract(acc, 2));
        let i3 = self.push(out, Type::Int, Op::Extract(acc, 3));
        let f0 = self.intr(out, Intrinsic::ToFloat, vec![i0]);
        let f1 = self.intr(out, Intrinsic::ToFloat, vec![i1]);
        let f2 = self.intr(out, Intrinsic::ToFloat, vec![i2]);
        let f3 = self.intr(out, Intrinsic::ToFloat, vec![i3]);

        let s0 = self.f32(out, LIMB0_SCALE);
        let s1 = self.f32(out, LIMB1_UNIT);
        let s2 = self.f32(out, LIMB2_UNIT);
        let s3 = self.f32(out, LIMB3_UNIT);

        let t0 = self.bin(out, BinaryOp::Mul, f0, s0);
        let t1 = self.bin(out, BinaryOp::Mul, f1, s1);
        let t2 = self.bin(out, BinaryOp::Mul, f2, s2);
        let t3 = self.bin(out, BinaryOp::Mul, f3, s3);

        // Sum small limbs first to preserve low-order bits before adding big limb.
        let low = self.bin(out, BinaryOp::Add, t3, t2);
        let mid = self.bin(out, BinaryOp::Add, low, t1);
        let total = self.bin(out, BinaryOp::Add, mid, t0);
        if scalar_ty == Type::Double {
            self.intr(out, Intrinsic::ToDouble, vec![total])
        } else {
            total
        }
    }

    /// Reconstructs an arbitrary value of type `ty` from `Rows<IVec4>`
    /// `acc_input` starting at `base_slot + *offset`.
    pub(crate) fn reconstruct_value_fixed_point(
        &mut self,
        out: &mut Vec<Instruction>,
        acc_input: u32,
        base_slot: ValueId,
        ty: Type,
        offset: &mut usize,
    ) -> ValueId {
        match ty {
            Type::Scalar(Scalar::Float | Scalar::Double) => {
                let slot = if *offset == 0 {
                    base_slot
                } else {
                    let o = self.i32(out, *offset as i32);
                    self.bin(out, BinaryOp::Add, base_slot, o)
                };
                *offset += 1;
                self.reconstruct_scalar_fixed_point(out, acc_input, slot, ty)
            }
            Type::Vector(s @ (Scalar::Float | Scalar::Double), n) => {
                let scalar_ty = Type::Scalar(s);
                let parts = (0..n)
                    .map(|_| {
                        self.reconstruct_value_fixed_point(
                            out, acc_input, base_slot, scalar_ty, offset,
                        )
                    })
                    .collect();
                self.push(out, ty, Op::Construct(parts))
            }
            Type::Matrix(s @ (Scalar::Float | Scalar::Double), n) => {
                let col_ty = Type::Vector(s, n);
                let parts = (0..n)
                    .map(|_| {
                        self.reconstruct_value_fixed_point(
                            out, acc_input, base_slot, col_ty, offset,
                        )
                    })
                    .collect();
                self.push(out, ty, Op::Construct(parts))
            }
            Type::Struct(idx) => {
                let fields: Vec<Type> = self.structs[idx as usize]
                    .fields
                    .iter()
                    .map(|f| f.ty)
                    .collect();
                let parts = fields
                    .into_iter()
                    .map(|fty| {
                        self.reconstruct_value_fixed_point(out, acc_input, base_slot, fty, offset)
                    })
                    .collect();
                self.push(out, ty, Op::Construct(parts))
            }
            _ => self.zero(out, ty),
        }
    }

    /// Computes the dynamic float-word offset of a [`Step`] path inside
    /// `root_ty`, returning `(offset_in_float_words, leaf_ty)`.
    pub(crate) fn part_float_offset(
        &mut self,
        out: &mut Vec<Instruction>,
        root_ty: Type,
        path: &[Step],
        live: &impl Fn(ValueId) -> ValueId,
    ) -> (ValueId, Type) {
        let mut cur_ty = root_ty;
        let mut acc = self.i32(out, 0);
        for step in path {
            match step {
                Step::Field(k) => {
                    let Type::Struct(idx) = cur_ty else {
                        let (_, fty) =
                            part_at(&self.structs, cur_ty, *k as usize).expect("valid field step");
                        let step_fw = match cur_ty {
                            Type::Vector(_, _) => *k as usize,
                            Type::Matrix(_, n) => *k as usize * usize::from(n),
                            _ => 0,
                        };
                        if step_fw > 0 {
                            let c = self.i32(out, step_fw as i32);
                            acc = self.bin(out, BinaryOp::Add, acc, c);
                        }
                        cur_ty = fty;
                        continue;
                    };
                    let before: usize = self.structs[idx as usize].fields[..*k as usize]
                        .iter()
                        .map(|f| float_words(&self.structs, f.ty))
                        .sum();
                    if before > 0 {
                        let c = self.i32(out, before as i32);
                        acc = self.bin(out, BinaryOp::Add, acc, c);
                    }
                    cur_ty = self.structs[idx as usize].fields[*k as usize].ty;
                }
                Step::Index(idx_val) => {
                    let (elem_ty, count, _) =
                        elements_of(&self.structs, cur_ty).expect("valid index step");
                    let zero_i = self.i32(out, 0);
                    let max_i = self.i32(out, count as i32 - 1);
                    let clamped =
                        self.intr(out, Intrinsic::Clamp, vec![live(*idx_val), zero_i, max_i]);
                    let stride = float_words(&self.structs, elem_ty);
                    if stride > 0 {
                        let stride_i = self.i32(out, stride as i32);
                        let delta = self.bin(out, BinaryOp::Mul, clamped, stride_i);
                        acc = self.bin(out, BinaryOp::Add, acc, delta);
                    }
                    cur_ty = elem_ty;
                }
            }
        }
        (acc, cur_ty)
    }

    /// Word size of `ty` in this builder's struct table.
    pub(crate) fn value_words(&self, ty: Type) -> usize {
        words(&self.structs, ty)
    }
}

/// Renumbers every [`ValueId`] in `function` into strict pre-order dense
/// `0, 1, 2, ...` matching [`crate::validate`].
pub(crate) fn renumber_function(function: &mut Function) {
    let mut map: HashMap<u32, ValueId> = HashMap::new();
    let mut next = 0u32;
    renumber_instructions(&mut function.body, &mut map, &mut next);
    for result in &mut function.results {
        *result = map[&result.0];
    }
    function.bindings.retain_mut(|(id, _)| {
        if let Some(&mapped) = map.get(&id.0) {
            *id = mapped;
            true
        } else {
            false
        }
    });
}

fn renumber_block(block: &mut Block, map: &mut HashMap<u32, ValueId>, next: &mut u32) {
    renumber_instructions(&mut block.body, map, next);
    block.result = map[&block.result.0];
}

fn renumber_instructions(
    body: &mut [Instruction],
    map: &mut HashMap<u32, ValueId>,
    next: &mut u32,
) {
    let resolve = |id: &mut ValueId, map: &HashMap<u32, ValueId>| {
        *id = map[&id.0];
    };
    for inst in body {
        let fresh = ValueId(*next);
        *next += 1;
        let old = inst.id.0;
        inst.id = fresh;
        // Rewrite operands BEFORE inserting `old -> fresh` (an instruction
        // cannot refer to itself, and nested blocks CAN refer to enclosing values).
        match &mut inst.op {
            Op::Unary(_, a) => resolve(a, map),
            Op::Binary(_, a, b) => {
                resolve(a, map);
                resolve(b, map);
            }
            Op::Construct(parts) | Op::Call(_, parts) | Op::Intrinsic(_, parts) => {
                for p in parts {
                    resolve(p, map);
                }
            }
            Op::Extract(a, _) => resolve(a, map),
            Op::Subscript(a, b) => {
                resolve(a, map);
                resolve(b, map);
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                resolve(condition, map);
                renumber_block(then, map, next);
                renumber_block(otherwise, map, next);
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                resolve(scrutinee, map);
                for (_, blk) in arms {
                    renumber_block(blk, map, next);
                }
                renumber_block(otherwise, map, next);
            }
            Op::Loop {
                bound,
                init,
                until,
                body,
                ..
            } => {
                if let Some(b) = bound {
                    resolve(b, map);
                }
                resolve(init, map);
                if let Some(u) = until {
                    renumber_block(u, map, next);
                }
                renumber_block(body, map, next);
            }
            Op::Each { body, .. } | Op::Lanes { body } => {
                renumber_block(body, map, next);
            }
            Op::At(_, a)
            | Op::AtLinear(_, a)
            | Op::Key(a)
            | Op::Typed(a)
            | Op::Button(a)
            | Op::Stick(a)
            | Op::Emit(a)
            | Op::Spend(a) => resolve(a, map),
            Op::Meet(Some(a)) => resolve(a, map),
            Op::AtFiltered { at, lod, grad, .. } => {
                resolve(at, map);
                if let Some(l) = lod {
                    resolve(l, map);
                }
                if let Some((dx, dy)) = grad {
                    resolve(dx, map);
                    resolve(dy, map);
                }
            }
            Op::Part { at, path, .. } => {
                if let Some(a) = at {
                    resolve(a, map);
                }
                for step in path {
                    if let Step::Index(i) = step {
                        resolve(i, map);
                    }
                }
            }
            Op::Put(_, a, b) | Op::Exchange(a, b) => {
                resolve(a, map);
                resolve(b, map);
            }
            Op::Const(_)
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
            | Op::Look
            | Op::Meet(None) => {}
        }
        map.insert(old, fresh);
    }
}
