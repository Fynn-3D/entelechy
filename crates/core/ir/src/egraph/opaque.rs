//! Alpha-canonical structural deduplication of pure opaque IR instructions
//! across modules lifted into a shared [`super::EGraph`].
//!
//! When [`super::prove_equivalent`] compares two Kernels that share identical
//! control-flow blocks (`If`/`Match`/`Loop`/`Each`), indexed reads (`At`/`Part`),
//! or helper `Call`s, giving identical pure computations the same `ENode::Opaque`
//! id lets the E-Graph unify surrounding algebraic rewrites while ensuring
//! [`super::probe_disagreement`] never invents counterexamples for unshared
//! opaque blocks.

use std::collections::HashMap;

use crate::{Block, Function, Instruction, Op, Step, StructDef, Type, Value, ValueId};

use super::core::{EGraph, Id};

/// Shared deduplication table for pure opaque IR instructions across two
/// modules lifted into the same [`EGraph`].
#[derive(Default)]
pub(super) struct OpaqueTable {
    by_key: HashMap<Vec<u8>, u32>,
}

impl OpaqueTable {
    /// Looks up or registers a pure opaque instruction, returning its shared
    /// opaque id, or `None` if the instruction is impure / side-effecting.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn intern(
        &mut self,
        eg: &EGraph,
        inst: &Instruction,
        structs: &[StructDef],
        functions: &[Function],
        value_ids: &HashMap<ValueId, Id>,
        next_opaque: &mut u32,
    ) -> Option<u32> {
        let mut fn_guard = vec![false; functions.len()];
        if !op_is_pure(&inst.op, functions, &mut fn_guard) {
            return None;
        }
        let mut buf = Vec::with_capacity(64);
        encode_type(&mut buf, inst.ty, structs);
        let locals = HashMap::new();
        let mut fn_depth = 0u32;
        if !encode_op(
            &mut buf,
            &inst.op,
            eg,
            structs,
            functions,
            value_ids,
            &locals,
            &mut fn_depth,
        ) {
            return None;
        }
        if let Some(&existing) = self.by_key.get(&buf) {
            return Some(existing);
        }
        let oid = *next_opaque;
        *next_opaque += 1;
        self.by_key.insert(buf, oid);
        Some(oid)
    }
}

fn op_is_pure(op: &Op, functions: &[Function], fn_guard: &mut [bool]) -> bool {
    match op {
        Op::Put(..) | Op::Emit(..) | Op::Spend(..) | Op::Look | Op::Exchange(..) | Op::Meet(..) => {
            false
        }
        Op::Lanes { body } => block_is_pure(body, functions, fn_guard),
        Op::If {
            then, otherwise, ..
        } => {
            block_is_pure(then, functions, fn_guard)
                && block_is_pure(otherwise, functions, fn_guard)
        }
        Op::Match {
            arms, otherwise, ..
        } => {
            arms.iter()
                .all(|(_, block)| block_is_pure(block, functions, fn_guard))
                && block_is_pure(otherwise, functions, fn_guard)
        }
        Op::Loop { until, body, .. } => {
            until
                .as_ref()
                .is_none_or(|b| block_is_pure(b, functions, fn_guard))
                && block_is_pure(body, functions, fn_guard)
        }
        Op::Each { body, .. } => block_is_pure(body, functions, fn_guard),
        Op::Call(idx, _) => {
            let i = *idx as usize;
            let Some(callee) = functions.get(i) else {
                return false;
            };
            if fn_guard[i] {
                return false;
            }
            fn_guard[i] = true;
            let ok = callee
                .body
                .iter()
                .all(|inst| op_is_pure(&inst.op, functions, fn_guard));
            fn_guard[i] = false;
            ok
        }
        _ => true,
    }
}

pub(super) fn is_block_pure(block: &Block, functions: &[Function]) -> bool {
    let mut fn_guard = vec![false; functions.len()];
    block_is_pure(block, functions, &mut fn_guard)
}

fn block_is_pure(block: &Block, functions: &[Function], fn_guard: &mut [bool]) -> bool {
    block
        .body
        .iter()
        .all(|inst| op_is_pure(&inst.op, functions, fn_guard))
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_i32(buf: &mut Vec<u8>, v: i32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn encode_type(buf: &mut Vec<u8>, ty: Type, structs: &[StructDef]) {
    match ty {
        Type::Scalar(s) => {
            buf.push(0);
            push_u32(buf, s as u32);
        }
        Type::Vector(s, n) => {
            buf.push(1);
            push_u32(buf, s as u32);
            buf.push(n);
        }
        Type::Matrix(s, n) => {
            buf.push(2);
            push_u32(buf, s as u32);
            buf.push(n);
        }
        Type::Struct(idx) => {
            buf.push(3);
            if let Some(def) = structs.get(idx as usize) {
                match def.element {
                    Some(elem_ty) => {
                        buf.push(1);
                        push_u32(buf, def.fields.len() as u32);
                        encode_type(buf, elem_ty, structs);
                    }
                    None => {
                        buf.push(0);
                        push_u32(buf, def.fields.len() as u32);
                        for field in &def.fields {
                            encode_type(buf, field.ty, structs);
                        }
                    }
                }
            } else {
                buf.push(2);
                push_u32(buf, idx);
            }
        }
    }
}

fn encode_val_ref(
    buf: &mut Vec<u8>,
    v: ValueId,
    eg: &EGraph,
    value_ids: &HashMap<ValueId, Id>,
    locals: &HashMap<ValueId, u32>,
) {
    if let Some(&local_idx) = locals.get(&v) {
        buf.push(1);
        push_u32(buf, local_idx);
    } else if let Some(&cid) = value_ids.get(&v) {
        buf.push(0);
        push_u32(buf, eg.find(cid).0);
    } else {
        buf.push(2);
        push_u32(buf, v.0);
    }
}

fn encode_value(buf: &mut Vec<u8>, val: &Value) {
    match val {
        Value::Float(v) => {
            buf.push(0);
            push_u32(buf, v.to_bits());
        }
        Value::Int(v) => {
            buf.push(1);
            push_i32(buf, *v);
        }
        Value::Bool(v) => {
            buf.push(2);
            buf.push(u8::from(*v));
        }
        Value::Vec2(v) => {
            buf.push(3);
            for x in v {
                push_u32(buf, x.to_bits());
            }
        }
        Value::Vec3(v) => {
            buf.push(4);
            for x in v {
                push_u32(buf, x.to_bits());
            }
        }
        Value::Vec4(v) => {
            buf.push(5);
            for x in v {
                push_u32(buf, x.to_bits());
            }
        }
        Value::IVec2(v) => {
            buf.push(6);
            for x in v {
                push_i32(buf, *x);
            }
        }
        Value::IVec3(v) => {
            buf.push(7);
            for x in v {
                push_i32(buf, *x);
            }
        }
        Value::IVec4(v) => {
            buf.push(8);
            for x in v {
                push_i32(buf, *x);
            }
        }
        Value::Mat2(v) => {
            buf.push(9);
            for x in v {
                push_u32(buf, x.to_bits());
            }
        }
        Value::Mat3(v) => {
            buf.push(10);
            for x in v.iter() {
                push_u32(buf, x.to_bits());
            }
        }
        Value::Mat4(v) => {
            buf.push(11);
            for x in v.iter() {
                push_u32(buf, x.to_bits());
            }
        }
        Value::Double(v) => {
            buf.push(12);
            push_u64(buf, v.to_bits());
        }
        Value::Long(v) => {
            buf.push(13);
            push_u64(buf, *v as u64);
        }
        Value::DVec2(v) => {
            buf.push(14);
            for x in v {
                push_u64(buf, x.to_bits());
            }
        }
        Value::DVec3(v) => {
            buf.push(15);
            for x in v.iter() {
                push_u64(buf, x.to_bits());
            }
        }
        Value::DVec4(v) => {
            buf.push(16);
            for x in v.iter() {
                push_u64(buf, x.to_bits());
            }
        }
        Value::LVec2(v) => {
            buf.push(17);
            for x in v {
                push_u64(buf, *x as u64);
            }
        }
        Value::LVec3(v) => {
            buf.push(18);
            for x in v.iter() {
                push_u64(buf, *x as u64);
            }
        }
        Value::DMat2(v) => {
            buf.push(19);
            for x in v.iter() {
                push_u64(buf, x.to_bits());
            }
        }
        Value::DMat3(v) => {
            buf.push(20);
            for x in v.iter() {
                push_u64(buf, x.to_bits());
            }
        }
        Value::DMat4(v) => {
            buf.push(21);
            for x in v.iter() {
                push_u64(buf, x.to_bits());
            }
        }
        Value::Record(fields) => {
            buf.push(22);
            push_u32(buf, fields.len() as u32);
            for field in fields {
                encode_value(buf, field);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_block(
    buf: &mut Vec<u8>,
    block: &Block,
    eg: &EGraph,
    structs: &[StructDef],
    functions: &[Function],
    value_ids: &HashMap<ValueId, Id>,
    outer_locals: &HashMap<ValueId, u32>,
    fn_depth: &mut u32,
) -> bool {
    let mut locals = outer_locals.clone();
    push_u32(buf, block.body.len() as u32);
    for inst in &block.body {
        encode_type(buf, inst.ty, structs);
        if !encode_op(
            buf, &inst.op, eg, structs, functions, value_ids, &locals, fn_depth,
        ) {
            return false;
        }
        let idx = locals.len() as u32;
        locals.insert(inst.id, idx);
    }
    encode_val_ref(buf, block.result, eg, value_ids, &locals);
    true
}

#[allow(clippy::too_many_arguments)]
fn encode_op(
    buf: &mut Vec<u8>,
    op: &Op,
    eg: &EGraph,
    structs: &[StructDef],
    functions: &[Function],
    value_ids: &HashMap<ValueId, Id>,
    locals: &HashMap<ValueId, u32>,
    fn_depth: &mut u32,
) -> bool {
    match op {
        Op::Const(val) => {
            buf.push(1);
            encode_value(buf, val);
        }
        Op::Param(i) => {
            buf.push(2);
            push_u32(buf, *i);
        }
        Op::Arg(i) => {
            buf.push(3);
            push_u32(buf, *i);
        }
        Op::Unary(u, a) => {
            buf.push(4);
            push_u32(buf, *u as u32);
            encode_val_ref(buf, *a, eg, value_ids, locals);
        }
        Op::Binary(b, x, y) => {
            buf.push(5);
            push_u32(buf, *b as u32);
            encode_val_ref(buf, *x, eg, value_ids, locals);
            encode_val_ref(buf, *y, eg, value_ids, locals);
        }
        Op::Construct(parts) => {
            buf.push(6);
            push_u32(buf, parts.len() as u32);
            for &p in parts {
                encode_val_ref(buf, p, eg, value_ids, locals);
            }
        }
        Op::Extract(src, idx) => {
            buf.push(7);
            encode_val_ref(buf, *src, eg, value_ids, locals);
            push_u32(buf, *idx);
        }
        Op::Subscript(a, i) => {
            buf.push(8);
            encode_val_ref(buf, *a, eg, value_ids, locals);
            encode_val_ref(buf, *i, eg, value_ids, locals);
        }
        Op::Call(fn_idx, args) => {
            buf.push(9);
            push_u32(buf, args.len() as u32);
            for &arg in args {
                encode_val_ref(buf, arg, eg, value_ids, locals);
            }
            if *fn_depth < 16
                && let Some(callee) = functions.get(*fn_idx as usize)
            {
                *fn_depth += 1;
                buf.push(1);
                push_u32(buf, callee.args.len() as u32);
                for &aty in &callee.args {
                    encode_type(buf, aty, structs);
                }
                let empty_outer = HashMap::new();
                let mut callee_locals = HashMap::new();
                push_u32(buf, callee.body.len() as u32);
                for inst in &callee.body {
                    encode_type(buf, inst.ty, structs);
                    if !encode_op(
                        buf,
                        &inst.op,
                        eg,
                        structs,
                        functions,
                        &empty_outer,
                        &callee_locals,
                        fn_depth,
                    ) {
                        *fn_depth -= 1;
                        return false;
                    }
                    let lid = callee_locals.len() as u32;
                    callee_locals.insert(inst.id, lid);
                }
                push_u32(buf, callee.results.len() as u32);
                for &r in &callee.results {
                    encode_val_ref(buf, r, eg, &empty_outer, &callee_locals);
                }
                *fn_depth -= 1;
            } else {
                return false;
            }
        }
        Op::Intrinsic(intr, args) => {
            buf.push(10);
            push_u32(buf, *intr as u32);
            push_u32(buf, args.len() as u32);
            for &arg in args {
                encode_val_ref(buf, arg, eg, value_ids, locals);
            }
        }
        Op::If {
            condition,
            then,
            otherwise,
        } => {
            buf.push(11);
            encode_val_ref(buf, *condition, eg, value_ids, locals);
            if !encode_block(
                buf, then, eg, structs, functions, value_ids, locals, fn_depth,
            ) || !encode_block(
                buf, otherwise, eg, structs, functions, value_ids, locals, fn_depth,
            ) {
                return false;
            }
        }
        Op::Match {
            scrutinee,
            arms,
            otherwise,
        } => {
            buf.push(12);
            encode_val_ref(buf, *scrutinee, eg, value_ids, locals);
            let mut sorted: Vec<(Vec<i32>, &Block)> = arms
                .iter()
                .map(|(keys, b)| {
                    let mut ks = keys.clone();
                    ks.sort_unstable();
                    (ks, b)
                })
                .collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            push_u32(buf, sorted.len() as u32);
            for (keys, block) in sorted {
                push_u32(buf, keys.len() as u32);
                for k in keys {
                    push_i32(buf, k);
                }
                if !encode_block(
                    buf, block, eg, structs, functions, value_ids, locals, fn_depth,
                ) {
                    return false;
                }
            }
            if !encode_block(
                buf, otherwise, eg, structs, functions, value_ids, locals, fn_depth,
            ) {
                return false;
            }
        }
        Op::Loop {
            count,
            bound,
            init,
            until,
            body,
        } => {
            buf.push(13);
            push_u32(buf, *count);
            match bound {
                None => buf.push(0),
                Some(v) => {
                    buf.push(1);
                    encode_val_ref(buf, *v, eg, value_ids, locals);
                }
            }
            encode_val_ref(buf, *init, eg, value_ids, locals);
            match until {
                None => buf.push(0),
                Some(block) => {
                    buf.push(1);
                    if !encode_block(
                        buf, block, eg, structs, functions, value_ids, locals, fn_depth,
                    ) {
                        return false;
                    }
                }
            }
            if !encode_block(
                buf, body, eg, structs, functions, value_ids, locals, fn_depth,
            ) {
                return false;
            }
        }
        Op::Each { count, body } => {
            buf.push(14);
            push_u32(buf, *count);
            if !encode_block(
                buf, body, eg, structs, functions, value_ids, locals, fn_depth,
            ) {
                return false;
            }
        }
        Op::Carried => buf.push(15),
        Op::Index => buf.push(16),
        Op::Coord => buf.push(17),
        Op::Domain => buf.push(18),
        Op::Time => buf.push(19),
        Op::Clock => buf.push(20),
        Op::Rate => buf.push(21),
        Op::Queued => buf.push(22),
        Op::Pointer => buf.push(23),
        Op::PointerDown => buf.push(24),
        Op::Button(v) => {
            buf.push(25);
            encode_val_ref(buf, *v, eg, value_ids, locals);
        }
        Op::Wheel => buf.push(26),
        Op::Pads => buf.push(27),
        Op::Stick(v) => {
            buf.push(28);
            encode_val_ref(buf, *v, eg, value_ids, locals);
        }
        Op::Window => buf.push(29),
        Op::Scale => buf.push(30),
        Op::Key(v) => {
            buf.push(31);
            encode_val_ref(buf, *v, eg, value_ids, locals);
        }
        Op::Typed(v) => {
            buf.push(32);
            encode_val_ref(buf, *v, eg, value_ids, locals);
        }
        Op::Element => buf.push(33),
        Op::Lane => buf.push(34),
        Op::Sample(i) => {
            buf.push(35);
            push_u32(buf, *i);
        }
        Op::At(i, at) => {
            buf.push(36);
            push_u32(buf, *i);
            encode_val_ref(buf, *at, eg, value_ids, locals);
        }
        Op::Part { input, at, path } => {
            buf.push(37);
            push_u32(buf, *input);
            match at {
                None => buf.push(0),
                Some(v) => {
                    buf.push(1);
                    encode_val_ref(buf, *v, eg, value_ids, locals);
                }
            }
            push_u32(buf, path.len() as u32);
            for step in path {
                match step {
                    Step::Field(k) => {
                        buf.push(0);
                        push_u32(buf, *k);
                    }
                    Step::Index(v) => {
                        buf.push(1);
                        encode_val_ref(buf, *v, eg, value_ids, locals);
                    }
                }
            }
        }
        Op::AtLinear(i, at) => {
            buf.push(38);
            push_u32(buf, *i);
            encode_val_ref(buf, *at, eg, value_ids, locals);
        }
        Op::AtFiltered {
            input,
            at,
            repeat,
            lod,
            grad,
        } => {
            buf.push(39);
            push_u32(buf, *input);
            encode_val_ref(buf, *at, eg, value_ids, locals);
            buf.push(u8::from(*repeat));
            match lod {
                None => buf.push(0),
                Some(v) => {
                    buf.push(1);
                    encode_val_ref(buf, *v, eg, value_ids, locals);
                }
            }
            match grad {
                None => buf.push(0),
                Some((dx, dy)) => {
                    buf.push(1);
                    encode_val_ref(buf, *dx, eg, value_ids, locals);
                    encode_val_ref(buf, *dy, eg, value_ids, locals);
                }
            }
        }
        Op::Count(i) => {
            buf.push(40);
            push_u32(buf, *i);
        }
        Op::Size(i) => {
            buf.push(41);
            push_u32(buf, *i);
        }
        Op::Lanes { body } => {
            buf.push(42);
            if !encode_block(
                buf, body, eg, structs, functions, value_ids, locals, fn_depth,
            ) {
                return false;
            }
        }
        Op::Exchange(..) | Op::Put(..) | Op::Emit(..) | Op::Spend(..) | Op::Look | Op::Meet(..) => {
            unreachable!("impure ops are filtered before encoding")
        }
    }
    true
}
