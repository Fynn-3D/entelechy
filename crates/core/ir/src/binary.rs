//! Compact, versioned binary codec for validated Entelechy IR [`Module`]s and
//! content-addressed IR cache packs.
//!
//! Decoded modules are always re-checked by [`crate::validate`], so stale,
//! truncated, or tampered cache payloads can never enter a runtime unchecked.

use std::collections::HashMap;

use entelechy_abi::{
    ABI_VERSION, Capabilities, Capability, PortType, Scalar, Schema, Shape, Type, Value,
};

use crate::{
    BinaryOp, Block, Combine, Field, Function, IR_VERSION, Instruction, Intrinsic, KernelId,
    MAX_ARRAY_COUNT, MAX_TYPE_DEPTH, Manifest, Mode, Module, Op, Param, Port, Step, StructDef,
    UnaryOp, Validated, ValueId, validate,
};

const MAGIC: &[u8; 12] = b"ENTELECHYIR\0";
const PACK_MAGIC: &[u8; 12] = b"ENTELECHYPK\0";
const FORMAT_VERSION: u32 = 2;
const MAX_ITEMS: usize = 1 << 20;
const MAX_NESTING: usize = MAX_TYPE_DEPTH + 8;
const MAX_BLOCK_NESTING: usize = 512;

fn encode_capability_bit(cap: Capability) -> u32 {
    match cap {
        Capability::FieldRead => 0,
        Capability::FieldWrite => 1,
        Capability::TimeRead => 2,
        Capability::InputRead => 3,
    }
}

fn encode_capabilities(caps: Capabilities) -> u32 {
    let mut mask = 0u32;
    for cap in Capability::ALL {
        if caps.contains(cap) {
            mask |= 1u32 << encode_capability_bit(cap);
        }
    }
    mask
}

fn decode_capabilities(mask: u32) -> Result<Capabilities, String> {
    let mut requires = Capabilities::none();
    let mut known = 0u32;
    for cap in Capability::ALL {
        let bit = 1u32 << encode_capability_bit(cap);
        known |= bit;
        if mask & bit != 0 {
            requires.insert(cap);
        }
    }
    if mask & !known != 0 {
        return Err(format!("invalid capability mask 0x{mask:x}"));
    }
    Ok(requires)
}

fn encode_binary(op: BinaryOp) -> u8 {
    match op {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::Rem => 4,
        BinaryOp::Less => 5,
        BinaryOp::LessEqual => 6,
        BinaryOp::Greater => 7,
        BinaryOp::GreaterEqual => 8,
        BinaryOp::Equal => 9,
        BinaryOp::NotEqual => 10,
        BinaryOp::And => 11,
        BinaryOp::Or => 12,
        BinaryOp::BitAnd => 13,
        BinaryOp::BitOr => 14,
        BinaryOp::BitXor => 15,
        BinaryOp::Shl => 16,
        BinaryOp::Shr => 17,
        BinaryOp::Ushr => 18,
    }
}

fn decode_binary(tag: u8) -> Result<BinaryOp, String> {
    Ok(match tag {
        0 => BinaryOp::Add,
        1 => BinaryOp::Sub,
        2 => BinaryOp::Mul,
        3 => BinaryOp::Div,
        4 => BinaryOp::Rem,
        5 => BinaryOp::Less,
        6 => BinaryOp::LessEqual,
        7 => BinaryOp::Greater,
        8 => BinaryOp::GreaterEqual,
        9 => BinaryOp::Equal,
        10 => BinaryOp::NotEqual,
        11 => BinaryOp::And,
        12 => BinaryOp::Or,
        13 => BinaryOp::BitAnd,
        14 => BinaryOp::BitOr,
        15 => BinaryOp::BitXor,
        16 => BinaryOp::Shl,
        17 => BinaryOp::Shr,
        18 => BinaryOp::Ushr,
        other => return Err(format!("invalid binary op tag {other}")),
    })
}

fn encode_intrinsic(intr: Intrinsic) -> u8 {
    match intr {
        Intrinsic::Floor => 0,
        Intrinsic::Ceil => 1,
        Intrinsic::Round => 2,
        Intrinsic::Sign => 3,
        Intrinsic::Log => 4,
        Intrinsic::Tan => 5,
        Intrinsic::Asin => 6,
        Intrinsic::Acos => 7,
        Intrinsic::Atan => 8,
        Intrinsic::Fract => 9,
        Intrinsic::Abs => 10,
        Intrinsic::Sqrt => 11,
        Intrinsic::Sin => 12,
        Intrinsic::Cos => 13,
        Intrinsic::Min => 14,
        Intrinsic::Max => 15,
        Intrinsic::Clamp => 16,
        Intrinsic::Mix => 17,
        Intrinsic::AddWrap => 18,
        Intrinsic::SubWrap => 19,
        Intrinsic::MulWrap => 20,
        Intrinsic::ToFloat => 21,
        Intrinsic::ToInt => 22,
        Intrinsic::ToDouble => 23,
        Intrinsic::ToLong => 24,
        Intrinsic::Pow => 25,
        Intrinsic::Exp => 26,
        Intrinsic::Step => 27,
        Intrinsic::Smoothstep => 28,
        Intrinsic::Atan2 => 29,
        Intrinsic::Trunc => 30,
        Intrinsic::Exp2 => 31,
        Intrinsic::Log2 => 32,
        Intrinsic::Sinh => 33,
        Intrinsic::Cosh => 34,
        Intrinsic::Tanh => 35,
        Intrinsic::Fma => 36,
        Intrinsic::Popcount => 37,
        Intrinsic::Clz => 38,
        Intrinsic::Ctz => 39,
        Intrinsic::Rotl => 40,
        Intrinsic::Rotr => 41,
        Intrinsic::Ult => 42,
        Intrinsic::Udiv => 43,
        Intrinsic::Urem => 44,
        Intrinsic::Mulhi => 45,
        Intrinsic::Umulhi => 46,
        Intrinsic::Bits => 47,
        Intrinsic::FromBits => 48,
        Intrinsic::StopGrad => 49,
    }
}

fn decode_intrinsic(tag: u8) -> Result<Intrinsic, String> {
    Ok(match tag {
        0 => Intrinsic::Floor,
        1 => Intrinsic::Ceil,
        2 => Intrinsic::Round,
        3 => Intrinsic::Sign,
        4 => Intrinsic::Log,
        5 => Intrinsic::Tan,
        6 => Intrinsic::Asin,
        7 => Intrinsic::Acos,
        8 => Intrinsic::Atan,
        9 => Intrinsic::Fract,
        10 => Intrinsic::Abs,
        11 => Intrinsic::Sqrt,
        12 => Intrinsic::Sin,
        13 => Intrinsic::Cos,
        14 => Intrinsic::Min,
        15 => Intrinsic::Max,
        16 => Intrinsic::Clamp,
        17 => Intrinsic::Mix,
        18 => Intrinsic::AddWrap,
        19 => Intrinsic::SubWrap,
        20 => Intrinsic::MulWrap,
        21 => Intrinsic::ToFloat,
        22 => Intrinsic::ToInt,
        23 => Intrinsic::ToDouble,
        24 => Intrinsic::ToLong,
        25 => Intrinsic::Pow,
        26 => Intrinsic::Exp,
        27 => Intrinsic::Step,
        28 => Intrinsic::Smoothstep,
        29 => Intrinsic::Atan2,
        30 => Intrinsic::Trunc,
        31 => Intrinsic::Exp2,
        32 => Intrinsic::Log2,
        33 => Intrinsic::Sinh,
        34 => Intrinsic::Cosh,
        35 => Intrinsic::Tanh,
        36 => Intrinsic::Fma,
        37 => Intrinsic::Popcount,
        38 => Intrinsic::Clz,
        39 => Intrinsic::Ctz,
        40 => Intrinsic::Rotl,
        41 => Intrinsic::Rotr,
        42 => Intrinsic::Ult,
        43 => Intrinsic::Udiv,
        44 => Intrinsic::Urem,
        45 => Intrinsic::Mulhi,
        46 => Intrinsic::Umulhi,
        47 => Intrinsic::Bits,
        48 => Intrinsic::FromBits,
        49 => Intrinsic::StopGrad,
        other => return Err(format!("invalid intrinsic tag {other}")),
    })
}

/// Encodes one validated IR [`Module`] into a standalone versioned binary blob.
pub fn encode_module(module: &Validated) -> Vec<u8> {
    let mut w = Writer::default();
    w.module(module);
    w.finish(MAGIC)
}

/// Decodes and validates one binary [`Module`] written by [`encode_module`].
pub fn decode_module(bytes: &[u8]) -> Result<Validated, String> {
    let mut r = Reader::open(bytes, MAGIC)?;
    let module = r.module()?;
    if !r.rest.is_empty() {
        return Err("trailing bytes in IR cache entry".to_owned());
    }
    Ok(module)
}

/// Encodes a batch of content-addressed `(digest, module)` entries into one
/// compact binary pack sharing a single interned string table (used for
/// pre-linked Creation Organ IR snapshots).
pub fn encode_pack(entries: &[([u8; 32], &Validated)]) -> Vec<u8> {
    let mut w = Writer::default();
    w.u32(entries.len() as u32);
    for (digest, module) in entries {
        w.body.extend_from_slice(digest);
        w.module(module);
    }
    w.finish(PACK_MAGIC)
}

/// Decodes and validates a binary pack written by [`encode_pack`].
pub fn decode_pack(bytes: &[u8]) -> Result<Vec<([u8; 32], Validated)>, String> {
    let mut r = Reader::open(bytes, PACK_MAGIC)?;
    let count = r.len(MAX_ITEMS)?;
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        let raw = r.bytes(32)?;
        let mut digest = [0u8; 32];
        digest.copy_from_slice(raw);
        let module = r.module()?;
        out.push((digest, module));
    }
    if !r.rest.is_empty() {
        return Err("trailing bytes in IR cache pack".to_owned());
    }
    Ok(out)
}

#[derive(Default)]
struct Writer {
    strings: Vec<String>,
    intern: HashMap<String, u32>,
    body: Vec<u8>,
}

fn push_leb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

impl Writer {
    fn finish(self, magic: &[u8; 12]) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + self.body.len());
        out.extend_from_slice(magic);
        push_leb(&mut out, u64::from(FORMAT_VERSION));
        push_leb(&mut out, u64::from(IR_VERSION));
        push_leb(&mut out, u64::from(ABI_VERSION));
        push_leb(&mut out, self.strings.len() as u64);
        for s in &self.strings {
            push_leb(&mut out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        out.extend_from_slice(&self.body);
        out
    }

    fn byte(&mut self, b: u8) {
        self.body.push(b);
    }

    fn bool(&mut self, b: bool) {
        self.byte(u8::from(b));
    }

    fn u32(&mut self, v: u32) {
        push_leb(&mut self.body, u64::from(v));
    }

    fn i32(&mut self, v: i32) {
        let zigzag = ((v << 1) ^ (v >> 31)) as u32;
        self.u32(zigzag);
    }

    fn i64(&mut self, v: i64) {
        let zigzag = ((v << 1) ^ (v >> 63)) as u64;
        push_leb(&mut self.body, zigzag);
    }

    fn f32(&mut self, v: f32) {
        self.body.extend_from_slice(&v.to_le_bytes());
    }

    fn f64(&mut self, v: f64) {
        self.body.extend_from_slice(&v.to_le_bytes());
    }

    fn str(&mut self, s: &str) {
        let idx = if let Some(&idx) = self.intern.get(s) {
            idx
        } else {
            let idx = self.strings.len() as u32;
            self.strings.push(s.to_owned());
            self.intern.insert(s.to_owned(), idx);
            idx
        };
        self.u32(idx);
    }

    fn list<T>(&mut self, items: &[T], mut f: impl FnMut(&mut Self, &T)) {
        self.u32(items.len() as u32);
        for item in items {
            f(self, item);
        }
    }

    fn opt<T>(&mut self, item: Option<&T>, f: impl FnOnce(&mut Self, &T)) {
        match item {
            None => self.byte(0),
            Some(v) => {
                self.byte(1);
                f(self, v);
            }
        }
    }

    fn tag_u32(&mut self, tag: u8, v: u32) {
        self.byte(tag);
        self.u32(v);
    }

    fn kernel_id(&mut self, id: &KernelId) {
        self.str(id.name());
        self.u32(id.version());
    }

    fn scalar(&mut self, s: Scalar) {
        self.byte(match s {
            Scalar::Float => 0,
            Scalar::Int => 1,
            Scalar::Bool => 2,
            Scalar::Double => 3,
            Scalar::Long => 4,
        });
    }

    fn ty(&mut self, ty: Type) {
        match ty {
            Type::Scalar(s) => {
                self.byte(0);
                self.scalar(s);
            }
            Type::Vector(s, n) => {
                self.byte(1);
                self.scalar(s);
                self.byte(n);
            }
            Type::Matrix(s, n) => {
                self.byte(2);
                self.scalar(s);
                self.byte(n);
            }
            Type::Struct(idx) => self.tag_u32(3, idx),
        }
    }

    fn shape(&mut self, shape: Shape) {
        self.byte(match shape {
            Shape::Rows => 0,
            Shape::Grid => 1,
            Shape::Volume => 2,
        });
    }

    fn port(&mut self, port: &Port) {
        self.str(&port.name);
        self.ty(port.ty.element);
        self.shape(port.ty.shape);
        self.str(&port.ty.schema.to_string());
    }

    fn f32s(&mut self, tag: u8, vs: &[f32]) {
        self.byte(tag);
        vs.iter().for_each(|x| self.f32(*x));
    }

    fn f64s(&mut self, tag: u8, vs: &[f64]) {
        self.byte(tag);
        vs.iter().for_each(|x| self.f64(*x));
    }

    fn i32s(&mut self, tag: u8, vs: &[i32]) {
        self.byte(tag);
        vs.iter().for_each(|x| self.i32(*x));
    }

    fn i64s(&mut self, tag: u8, vs: &[i64]) {
        self.byte(tag);
        vs.iter().for_each(|x| self.i64(*x));
    }

    fn value(&mut self, value: &Value) {
        match value {
            Value::Float(v) => self.f32s(0, &[*v]),
            Value::Int(v) => self.i32s(1, &[*v]),
            Value::Bool(v) => {
                self.byte(2);
                self.bool(*v);
            }
            Value::Vec2(v) => self.f32s(3, v),
            Value::Vec3(v) => self.f32s(4, v),
            Value::Vec4(v) => self.f32s(5, v),
            Value::IVec2(v) => self.i32s(6, v),
            Value::IVec3(v) => self.i32s(7, v),
            Value::IVec4(v) => self.i32s(8, v),
            Value::Mat2(v) => self.f32s(9, v),
            Value::Mat3(v) => self.f32s(10, v.as_slice()),
            Value::Mat4(v) => self.f32s(11, v.as_slice()),
            Value::Double(v) => self.f64s(12, &[*v]),
            Value::Long(v) => self.i64s(13, &[*v]),
            Value::DVec2(v) => self.f64s(14, v),
            Value::DVec3(v) => self.f64s(15, v.as_slice()),
            Value::DVec4(v) => self.f64s(16, v.as_slice()),
            Value::LVec2(v) => self.i64s(17, v),
            Value::LVec3(v) => self.i64s(18, v.as_slice()),
            Value::DMat2(v) => self.f64s(19, v.as_slice()),
            Value::DMat3(v) => self.f64s(20, v.as_slice()),
            Value::DMat4(v) => self.f64s(21, v.as_slice()),
            Value::Record(items) => {
                self.byte(22);
                self.list(items, Self::value);
            }
        }
    }

    fn combine(&mut self, c: Combine) {
        self.byte(match c {
            Combine::Sum => 0,
            Combine::Min => 1,
            Combine::Max => 2,
            Combine::Last => 3,
        });
    }

    fn module(&mut self, m: &Module) {
        self.kernel_id(&m.manifest.id);
        match m.manifest.mode {
            Mode::Map => self.byte(0),
            Mode::Reduce => self.byte(1),
            Mode::Scan => self.byte(2),
            Mode::Scatter { base, combine } => {
                self.tag_u32(3, base);
                self.combine(combine);
            }
            Mode::Prefix { combine } => {
                self.byte(4);
                self.combine(combine);
            }
            Mode::Group { size } => self.tag_u32(5, size),
        }
        self.u32(encode_capabilities(m.manifest.requires));
        self.list(&m.manifest.inputs, Self::port);
        self.list(&m.manifest.params, |w, p| {
            w.str(&p.name);
            w.ty(p.ty);
            w.value(&p.default);
        });
        self.list(&m.manifest.outputs, Self::port);
        self.list(&m.manifest.memories, |w, name| w.str(name));
        self.u32(m.manifest.budget);
        self.list(&m.structs, |w, s| match s.element {
            Some(elem) => {
                w.byte(1);
                w.str(&s.name);
                w.ty(elem);
                w.u32(s.fields.len() as u32);
            }
            None => {
                w.byte(0);
                w.str(&s.name);
                w.list(&s.fields, |w, f| {
                    w.str(&f.name);
                    w.ty(f.ty);
                });
            }
        });
        self.list(&m.functions, Self::function);
        self.function(&m.entry);
        self.opt(m.merge.as_ref(), Self::function);
        self.opt(m.init.as_ref(), Self::function);
    }

    fn function(&mut self, f: &Function) {
        self.str(&f.name);
        self.list(&f.args, |w, &ty| w.ty(ty));
        self.list(&f.body, Self::instruction);
        self.list(&f.results, |w, id| w.u32(id.0));
        self.list(&f.bindings, |w, (id, name)| {
            w.u32(id.0);
            w.str(name);
        });
    }

    fn block(&mut self, b: &Block) {
        self.list(&b.body, Self::instruction);
        self.u32(b.result.0);
    }

    fn instruction(&mut self, inst: &Instruction) {
        self.ty(inst.ty);
        match &inst.op {
            Op::Const(v) => {
                self.byte(0);
                self.value(v);
            }
            Op::Param(i) => self.tag_u32(1, *i),
            Op::Arg(i) => self.tag_u32(2, *i),
            Op::Unary(op, a) => {
                self.byte(3);
                self.byte(match op {
                    UnaryOp::Neg => 0,
                    UnaryOp::Not => 1,
                });
                self.u32(a.0);
            }
            Op::Binary(op, a, b) => {
                self.byte(4);
                self.byte(encode_binary(*op));
                self.u32(a.0);
                self.u32(b.0);
            }
            Op::Construct(vs) => {
                self.byte(5);
                self.list(vs, |w, v| w.u32(v.0));
            }
            Op::Extract(v, k) => {
                self.tag_u32(6, v.0);
                self.u32(*k);
            }
            Op::Subscript(v, idx) => {
                self.tag_u32(7, v.0);
                self.u32(idx.0);
            }
            Op::Call(fn_idx, args) => {
                self.tag_u32(8, *fn_idx);
                self.list(args, |w, v| w.u32(v.0));
            }
            Op::Intrinsic(intr, args) => {
                self.byte(9);
                self.byte(encode_intrinsic(*intr));
                self.list(args, |w, v| w.u32(v.0));
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                self.tag_u32(10, condition.0);
                self.block(then);
                self.block(otherwise);
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                self.tag_u32(11, scrutinee.0);
                self.list(arms, |w, (vals, blk)| {
                    w.list(vals, |w, &v| w.i32(v));
                    w.block(blk);
                });
                self.block(otherwise);
            }
            Op::Loop {
                count,
                bound,
                init,
                until,
                body,
            } => {
                self.tag_u32(12, *count);
                self.opt(bound.as_ref(), |w, id| w.u32(id.0));
                self.u32(init.0);
                self.opt(until.as_ref(), Self::block);
                self.block(body);
            }
            Op::Each { count, body } => {
                self.tag_u32(13, *count);
                self.block(body);
            }
            Op::Carried => self.byte(14),
            Op::Index => self.byte(15),
            Op::Coord => self.byte(16),
            Op::Domain => self.byte(17),
            Op::Time => self.byte(18),
            Op::Clock => self.byte(19),
            Op::Rate => self.byte(20),
            Op::Queued => self.byte(21),
            Op::Pointer => self.byte(22),
            Op::PointerDown => self.byte(23),
            Op::Button(v) => self.tag_u32(24, v.0),
            Op::Wheel => self.byte(25),
            Op::Pads => self.byte(26),
            Op::Stick(v) => self.tag_u32(27, v.0),
            Op::Window => self.byte(28),
            Op::Scale => self.byte(29),
            Op::Key(v) => self.tag_u32(30, v.0),
            Op::Typed(v) => self.tag_u32(31, v.0),
            Op::Element => self.byte(32),
            Op::Lane => self.byte(33),
            Op::Exchange(a, b) => {
                self.tag_u32(34, a.0);
                self.u32(b.0);
            }
            Op::Sample(i) => self.tag_u32(35, *i),
            Op::At(i, v) => {
                self.tag_u32(36, *i);
                self.u32(v.0);
            }
            Op::Part { input, at, path } => {
                self.tag_u32(37, *input);
                self.opt(at.as_ref(), |w, v| w.u32(v.0));
                self.list(path, |w, step| match step {
                    Step::Field(k) => w.tag_u32(0, *k),
                    Step::Index(v) => w.tag_u32(1, v.0),
                });
            }
            Op::AtLinear(i, v) => {
                self.tag_u32(38, *i);
                self.u32(v.0);
            }
            Op::Count(i) => self.tag_u32(39, *i),
            Op::Size(i) => self.tag_u32(40, *i),
            Op::Put(i, at, v) => {
                self.tag_u32(41, *i);
                self.u32(at.0);
                self.u32(v.0);
            }
            Op::Emit(v) => self.tag_u32(42, v.0),
            Op::Spend(v) => self.tag_u32(43, v.0),
            Op::Look => self.byte(44),
            Op::Lanes { body } => {
                self.byte(45);
                self.block(body);
            }
            Op::Meet(v) => {
                self.byte(46);
                self.opt(v.as_ref(), |w, id| w.u32(id.0));
            }
            Op::AtFiltered {
                input,
                at,
                repeat,
                lod,
                grad,
            } => {
                self.tag_u32(47, *input);
                self.u32(at.0);
                self.bool(*repeat);
                self.opt(lod.as_ref(), |w, id| w.u32(id.0));
                self.opt(grad.as_ref(), |w, (dx, dy)| {
                    w.u32(dx.0);
                    w.u32(dy.0);
                });
            }
        }
    }
}

struct Reader<'a> {
    strings: Vec<String>,
    rest: &'a [u8],
}

fn read_leb(rest: &mut &[u8]) -> Result<u64, String> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let (&b, tail) = rest
            .split_first()
            .ok_or_else(|| "IR cache ended unexpectedly".to_owned())?;
        *rest = tail;
        if shift >= 64 || (shift == 63 && (b & 0x7f) > 1) {
            return Err("IR cache integer overflow".to_owned());
        }
        val |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

impl<'a> Reader<'a> {
    fn open(bytes: &'a [u8], magic: &[u8; 12]) -> Result<Self, String> {
        let mut rest = bytes
            .strip_prefix(magic)
            .ok_or_else(|| "invalid IR cache header".to_owned())?;
        let ver = u32::try_from(read_leb(&mut rest)?).map_err(|_| "bad IR cache version")?;
        if ver != FORMAT_VERSION {
            return Err(format!("IR cache format v{ver} != v{FORMAT_VERSION}"));
        }
        let ir = u32::try_from(read_leb(&mut rest)?).map_err(|_| "bad IR version")?;
        if ir != IR_VERSION {
            return Err(format!("IR cache IR v{ir} != v{IR_VERSION}"));
        }
        let abi = u32::try_from(read_leb(&mut rest)?).map_err(|_| "bad ABI version")?;
        if abi != ABI_VERSION {
            return Err(format!("IR cache ABI v{abi} != v{ABI_VERSION}"));
        }
        let count = usize::try_from(read_leb(&mut rest)?).map_err(|_| "bad string count")?;
        if count > MAX_ITEMS {
            return Err("IR cache string table too large".to_owned());
        }
        let mut strings = Vec::with_capacity(count.min(4096));
        for _ in 0..count {
            let len = usize::try_from(read_leb(&mut rest)?).map_err(|_| "bad string length")?;
            if len > rest.len() {
                return Err("IR cache string truncated".to_owned());
            }
            let (raw, tail) = rest.split_at(len);
            rest = tail;
            let text = std::str::from_utf8(raw).map_err(|_| "IR cache string not UTF-8")?;
            strings.push(text.to_owned());
        }
        Ok(Self { strings, rest })
    }

    fn byte(&mut self) -> Result<u8, String> {
        let (&b, tail) = self
            .rest
            .split_first()
            .ok_or_else(|| "IR cache ended unexpectedly".to_owned())?;
        self.rest = tail;
        Ok(b)
    }

    fn bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        if len > self.rest.len() {
            return Err("IR cache ended unexpectedly".to_owned());
        }
        let (head, tail) = self.rest.split_at(len);
        self.rest = tail;
        Ok(head)
    }

    fn bool(&mut self) -> Result<bool, String> {
        match self.byte()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(format!("invalid IR cache bool tag {other}")),
        }
    }

    fn u32(&mut self) -> Result<u32, String> {
        u32::try_from(read_leb(&mut self.rest)?).map_err(|_| "IR cache u32 overflow".to_owned())
    }

    fn i32(&mut self) -> Result<i32, String> {
        let u = self.u32()?;
        Ok(((u >> 1) as i32) ^ -((u & 1) as i32))
    }

    fn i64(&mut self) -> Result<i64, String> {
        let u = read_leb(&mut self.rest)?;
        Ok(((u >> 1) as i64) ^ -((u & 1) as i64))
    }

    fn f32(&mut self) -> Result<f32, String> {
        let b: [u8; 4] = self.bytes(4)?.try_into().expect("4 bytes");
        Ok(f32::from_le_bytes(b))
    }

    fn f64(&mut self) -> Result<f64, String> {
        let b: [u8; 8] = self.bytes(8)?.try_into().expect("8 bytes");
        Ok(f64::from_le_bytes(b))
    }

    fn len(&mut self, most: usize) -> Result<usize, String> {
        let n = self.u32()? as usize;
        if n > most {
            return Err(format!("IR cache list length {n} exceeds limit {most}"));
        }
        Ok(n)
    }

    fn str(&mut self) -> Result<String, String> {
        let idx = self.u32()? as usize;
        self.strings
            .get(idx)
            .cloned()
            .ok_or_else(|| format!("IR cache string index {idx} out of bounds"))
    }

    fn list<T>(
        &mut self,
        most: usize,
        mut f: impl FnMut(&mut Self) -> Result<T, String>,
    ) -> Result<Vec<T>, String> {
        let n = self.len(most)?;
        let mut out = Vec::with_capacity(n.min(1024));
        for _ in 0..n {
            out.push(f(self)?);
        }
        Ok(out)
    }

    fn opt<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        match self.byte()? {
            0 => Ok(None),
            1 => Ok(Some(f(self)?)),
            other => Err(format!("invalid IR cache option tag {other}")),
        }
    }

    fn kernel_id(&mut self) -> Result<KernelId, String> {
        let name = self.str()?;
        let version = self.u32()?;
        KernelId::new(&name, version).map_err(|e| e.to_string())
    }

    fn scalar(&mut self) -> Result<Scalar, String> {
        match self.byte()? {
            0 => Ok(Scalar::Float),
            1 => Ok(Scalar::Int),
            2 => Ok(Scalar::Bool),
            3 => Ok(Scalar::Double),
            4 => Ok(Scalar::Long),
            other => Err(format!("invalid scalar tag {other}")),
        }
    }

    fn ty(&mut self) -> Result<Type, String> {
        match self.byte()? {
            0 => Ok(Type::Scalar(self.scalar()?)),
            1 => Ok(Type::Vector(self.scalar()?, self.byte()?)),
            2 => Ok(Type::Matrix(self.scalar()?, self.byte()?)),
            3 => Ok(Type::Struct(self.u32()?)),
            other => Err(format!("invalid type tag {other}")),
        }
    }

    fn shape(&mut self) -> Result<Shape, String> {
        match self.byte()? {
            0 => Ok(Shape::Rows),
            1 => Ok(Shape::Grid),
            2 => Ok(Shape::Volume),
            other => Err(format!("invalid shape tag {other}")),
        }
    }

    fn port(&mut self) -> Result<Port, String> {
        let name = self.str()?;
        let element = self.ty()?;
        let shape = self.shape()?;
        let schema: Schema = self.str()?.parse()?;
        Ok(Port {
            name,
            ty: PortType {
                element,
                shape,
                schema,
            },
        })
    }

    fn value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > MAX_NESTING {
            return Err("IR cache value nesting exceeds limit".to_owned());
        }
        macro_rules! arr {
            ($n:expr, $zero:expr, $read:ident) => {{
                let mut out = [$zero; $n];
                for slot in &mut out {
                    *slot = self.$read()?;
                }
                out
            }};
        }
        Ok(match self.byte()? {
            0 => Value::Float(self.f32()?),
            1 => Value::Int(self.i32()?),
            2 => Value::Bool(self.bool()?),
            3 => Value::Vec2(arr!(2, 0.0, f32)),
            4 => Value::Vec3(arr!(3, 0.0, f32)),
            5 => Value::Vec4(arr!(4, 0.0, f32)),
            6 => Value::IVec2(arr!(2, 0, i32)),
            7 => Value::IVec3(arr!(3, 0, i32)),
            8 => Value::IVec4(arr!(4, 0, i32)),
            9 => Value::Mat2(arr!(4, 0.0, f32)),
            10 => Value::Mat3(Box::new(arr!(9, 0.0, f32))),
            11 => Value::Mat4(Box::new(arr!(16, 0.0, f32))),
            12 => Value::Double(self.f64()?),
            13 => Value::Long(self.i64()?),
            14 => Value::DVec2(arr!(2, 0.0, f64)),
            15 => Value::DVec3(Box::new(arr!(3, 0.0, f64))),
            16 => Value::DVec4(Box::new(arr!(4, 0.0, f64))),
            17 => Value::LVec2(arr!(2, 0, i64)),
            18 => Value::LVec3(Box::new(arr!(3, 0, i64))),
            19 => Value::DMat2(Box::new(arr!(4, 0.0, f64))),
            20 => Value::DMat3(Box::new(arr!(9, 0.0, f64))),
            21 => Value::DMat4(Box::new(arr!(16, 0.0, f64))),
            22 => Value::Record(self.list(MAX_ITEMS, |r| r.value(depth + 1))?),
            other => return Err(format!("invalid value tag {other}")),
        })
    }

    fn combine(&mut self) -> Result<Combine, String> {
        match self.byte()? {
            0 => Ok(Combine::Sum),
            1 => Ok(Combine::Min),
            2 => Ok(Combine::Max),
            3 => Ok(Combine::Last),
            other => Err(format!("invalid combine tag {other}")),
        }
    }

    fn module(&mut self) -> Result<Validated, String> {
        let id = self.kernel_id()?;
        let mode = match self.byte()? {
            0 => Mode::Map,
            1 => Mode::Reduce,
            2 => Mode::Scan,
            3 => Mode::Scatter {
                base: self.u32()?,
                combine: self.combine()?,
            },
            4 => Mode::Prefix {
                combine: self.combine()?,
            },
            5 => Mode::Group { size: self.u32()? },
            other => return Err(format!("invalid mode tag {other}")),
        };
        let mask = self.u32()?;
        let requires = decode_capabilities(mask)?;
        let inputs = self.list(MAX_ITEMS, Self::port)?;
        let params = self.list(MAX_ITEMS, |r| {
            Ok(Param {
                name: r.str()?,
                ty: r.ty()?,
                default: r.value(0)?,
            })
        })?;
        let outputs = self.list(MAX_ITEMS, Self::port)?;
        let memories = self.list(MAX_ITEMS, Self::str)?;
        let budget = self.u32()?;
        let structs = self.list(MAX_ITEMS, |r| match r.byte()? {
            0 => Ok(StructDef {
                name: r.str()?,
                fields: r.list(MAX_ITEMS, |r| {
                    Ok(Field {
                        name: r.str()?,
                        ty: r.ty()?,
                    })
                })?,
                element: None,
            }),
            1 => {
                let name = r.str()?;
                let elem = r.ty()?;
                let count = r.u32()?;
                if count == 0 || count > MAX_ARRAY_COUNT {
                    return Err(format!("invalid array length {count}"));
                }
                Ok(StructDef {
                    name,
                    fields: (0..count)
                        .map(|k| Field {
                            name: k.to_string(),
                            ty: elem,
                        })
                        .collect(),
                    element: Some(elem),
                })
            }
            other => Err(format!("invalid struct tag {other}")),
        })?;
        let functions = self.list(MAX_ITEMS, Self::function)?;
        let entry = self.function()?;
        let merge = self.opt(Self::function)?;
        let init = self.opt(Self::function)?;
        let module = Module {
            manifest: Manifest {
                id,
                mode,
                requires,
                inputs,
                params,
                outputs,
                memories,
                budget,
            },
            structs,
            functions,
            entry,
            merge,
            init,
        };
        validate(module).map_err(|e| format!("invalid cached Kernel IR: {e}"))
    }

    fn function(&mut self) -> Result<Function, String> {
        let name = self.str()?;
        let args = self.list(MAX_ITEMS, Self::ty)?;
        let mut next = 0u32;
        let body = self.list(MAX_ITEMS, |r| r.instruction(&mut next, 0))?;
        let results = self.list(MAX_ITEMS, |r| Ok(ValueId(r.u32()?)))?;
        let bindings = self.list(MAX_ITEMS, |r| {
            let id = ValueId(r.u32()?);
            if id.0 >= next {
                return Err(format!("IR cache binding value {} out of bounds", id.0));
            }
            Ok((id, r.str()?))
        })?;
        Ok(Function {
            name,
            args,
            body,
            results,
            bindings,
        })
    }

    fn block(&mut self, next: &mut u32, depth: usize) -> Result<Block, String> {
        if depth > MAX_BLOCK_NESTING {
            return Err("IR cache block nesting exceeds limit".to_owned());
        }
        let body = self.list(MAX_ITEMS, |r| r.instruction(next, depth + 1))?;
        let result = ValueId(self.u32()?);
        Ok(Block { body, result })
    }

    fn instruction(&mut self, next: &mut u32, depth: usize) -> Result<Instruction, String> {
        let id = ValueId(*next);
        *next = next
            .checked_add(1)
            .ok_or_else(|| "IR cache instruction count overflow".to_owned())?;
        let ty = self.ty()?;
        let vid = |r: &mut Self| Ok::<ValueId, String>(ValueId(r.u32()?));
        let op = match self.byte()? {
            0 => Op::Const(self.value(0)?),
            1 => Op::Param(self.u32()?),
            2 => Op::Arg(self.u32()?),
            3 => Op::Unary(
                match self.byte()? {
                    0 => UnaryOp::Neg,
                    1 => UnaryOp::Not,
                    t => return Err(format!("invalid unary tag {t}")),
                },
                vid(self)?,
            ),
            4 => {
                let bin = decode_binary(self.byte()?)?;
                Op::Binary(bin, vid(self)?, vid(self)?)
            }
            5 => Op::Construct(self.list(MAX_ITEMS, vid)?),
            6 => Op::Extract(vid(self)?, self.u32()?),
            7 => Op::Subscript(vid(self)?, vid(self)?),
            8 => Op::Call(self.u32()?, self.list(MAX_ITEMS, vid)?),
            9 => {
                let intr = decode_intrinsic(self.byte()?)?;
                Op::Intrinsic(intr, self.list(MAX_ITEMS, vid)?)
            }
            10 => Op::If {
                condition: vid(self)?,
                then: self.block(next, depth)?,
                otherwise: self.block(next, depth)?,
            },
            11 => Op::Match {
                scrutinee: vid(self)?,
                arms: self.list(MAX_ITEMS, |r| {
                    Ok((r.list(MAX_ITEMS, Self::i32)?, r.block(next, depth)?))
                })?,
                otherwise: self.block(next, depth)?,
            },
            12 => Op::Loop {
                count: self.u32()?,
                bound: self.opt(vid)?,
                init: vid(self)?,
                until: self.opt(|r| r.block(next, depth))?,
                body: self.block(next, depth)?,
            },
            13 => Op::Each {
                count: self.u32()?,
                body: self.block(next, depth)?,
            },
            14 => Op::Carried,
            15 => Op::Index,
            16 => Op::Coord,
            17 => Op::Domain,
            18 => Op::Time,
            19 => Op::Clock,
            20 => Op::Rate,
            21 => Op::Queued,
            22 => Op::Pointer,
            23 => Op::PointerDown,
            24 => Op::Button(vid(self)?),
            25 => Op::Wheel,
            26 => Op::Pads,
            27 => Op::Stick(vid(self)?),
            28 => Op::Window,
            29 => Op::Scale,
            30 => Op::Key(vid(self)?),
            31 => Op::Typed(vid(self)?),
            32 => Op::Element,
            33 => Op::Lane,
            34 => Op::Exchange(vid(self)?, vid(self)?),
            35 => Op::Sample(self.u32()?),
            36 => Op::At(self.u32()?, vid(self)?),
            37 => Op::Part {
                input: self.u32()?,
                at: self.opt(vid)?,
                path: self.list(MAX_ITEMS, |r| match r.byte()? {
                    0 => Ok(Step::Field(r.u32()?)),
                    1 => Ok(Step::Index(ValueId(r.u32()?))),
                    t => Err(format!("invalid step tag {t}")),
                })?,
            },
            38 => Op::AtLinear(self.u32()?, vid(self)?),
            39 => Op::Count(self.u32()?),
            40 => Op::Size(self.u32()?),
            41 => Op::Put(self.u32()?, vid(self)?, vid(self)?),
            42 => Op::Emit(vid(self)?),
            43 => Op::Spend(vid(self)?),
            44 => Op::Look,
            45 => Op::Lanes {
                body: self.block(next, depth)?,
            },
            46 => Op::Meet(self.opt(vid)?),
            47 => Op::AtFiltered {
                input: self.u32()?,
                at: vid(self)?,
                repeat: self.bool()?,
                lod: self.opt(vid)?,
                grad: self.opt(|r| Ok((vid(r)?, vid(r)?)))?,
            },
            other => return Err(format!("invalid instruction tag {other}")),
        };
        Ok(Instruction { id, ty, op })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_module() -> Validated {
        let mut requires = Capabilities::none();
        requires.insert(Capability::FieldWrite);
        let module = Module {
            manifest: Manifest {
                id: KernelId::new("test.roundtrip", 1).unwrap(),
                mode: Mode::Map,
                requires,
                inputs: Vec::new(),
                params: vec![Param {
                    name: "gain".to_owned(),
                    ty: Type::Scalar(Scalar::Float),
                    default: Value::Float(1.5),
                }],
                outputs: vec![Port {
                    name: "result".to_owned(),
                    ty: PortType {
                        element: Type::Scalar(Scalar::Float),
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: Vec::new(),
                budget: crate::DEFAULT_BUDGET,
            },
            structs: Vec::new(),
            functions: Vec::new(),
            entry: Function {
                name: "entry".to_owned(),
                args: Vec::new(),
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Scalar(Scalar::Float),
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Scalar(Scalar::Float),
                        op: Op::Const(Value::Float(2.0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Scalar(Scalar::Float),
                        op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(1)),
                    },
                ],
                results: vec![ValueId(2)],
                bindings: vec![
                    (ValueId(0), "g".to_owned()),
                    (ValueId(2), "scaled".to_owned()),
                ],
            },
            merge: None,
            init: None,
        };
        validate(module).unwrap()
    }

    #[test]
    fn module_and_pack_round_trip() {
        let m = sample_module();
        let bytes = encode_module(&m);
        let decoded = decode_module(&bytes).unwrap();
        assert_eq!(*decoded, *m);
        assert_eq!(decoded.entry.bindings, m.entry.bindings);

        let digest = [0x42u8; 32];
        let pack = encode_pack(&[(digest, &m)]);
        let entries = decode_pack(&pack).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].0, digest);
        assert_eq!(*entries[0].1, *m);
    }

    #[test]
    fn wire_tags_cover_every_binary_intrinsic_and_capability() {
        let all_binaries = [
            BinaryOp::Add,
            BinaryOp::Sub,
            BinaryOp::Mul,
            BinaryOp::Div,
            BinaryOp::Rem,
            BinaryOp::Less,
            BinaryOp::LessEqual,
            BinaryOp::Greater,
            BinaryOp::GreaterEqual,
            BinaryOp::Equal,
            BinaryOp::NotEqual,
            BinaryOp::And,
            BinaryOp::Or,
            BinaryOp::BitAnd,
            BinaryOp::BitOr,
            BinaryOp::BitXor,
            BinaryOp::Shl,
            BinaryOp::Shr,
            BinaryOp::Ushr,
        ];
        let mut seen_bin = std::collections::HashSet::new();
        for op in all_binaries {
            let tag = encode_binary(op);
            assert!(seen_bin.insert(tag), "duplicate binary tag {tag}");
            assert_eq!(decode_binary(tag).unwrap(), op);
        }
        assert!(decode_binary(all_binaries.len() as u8).is_err());

        let mut seen_intr = std::collections::HashSet::new();
        for (intr, _) in Intrinsic::ALL {
            let tag = encode_intrinsic(intr);
            assert!(seen_intr.insert(tag), "duplicate intrinsic tag {tag}");
            assert_eq!(decode_intrinsic(tag).unwrap(), intr);
        }
        assert!(decode_intrinsic(Intrinsic::ALL.len() as u8).is_err());

        let mut all_caps = Capabilities::none();
        let mut seen_bits = std::collections::HashSet::new();
        for cap in Capability::ALL {
            let bit = encode_capability_bit(cap);
            assert!(seen_bits.insert(bit), "duplicate capability bit {bit}");
            all_caps.insert(cap);
            let mut single = Capabilities::none();
            single.insert(cap);
            assert_eq!(
                decode_capabilities(encode_capabilities(single)).unwrap(),
                single
            );
        }
        assert_eq!(
            decode_capabilities(encode_capabilities(all_caps)).unwrap(),
            all_caps
        );
        assert!(decode_capabilities(1u32 << 31).is_err());
    }

    #[test]
    fn complex_control_flow_structs_and_group_round_trip() {
        let mut requires = Capabilities::none();
        requires.insert(Capability::FieldRead);
        requires.insert(Capability::FieldWrite);
        let arr_ty = Type::Struct(0);
        let pair_ty = Type::Struct(1);
        let pair_schema = Schema::new(vec![Scalar::Float, Scalar::Float, Scalar::Float]);
        let module = Module {
            manifest: Manifest {
                id: KernelId::new("test.complex", 2).unwrap(),
                mode: Mode::Group { size: 16 },
                requires,
                inputs: vec![Port {
                    name: "src".to_owned(),
                    ty: PortType {
                        element: pair_ty,
                        shape: Shape::Rows,
                        schema: pair_schema.clone(),
                    },
                }],
                params: vec![Param {
                    name: "cfg".to_owned(),
                    ty: pair_ty,
                    default: Value::Record(vec![
                        Value::Float(1.0),
                        Value::Record(vec![Value::Float(2.0), Value::Float(3.0)]),
                    ]),
                }],
                outputs: vec![Port {
                    name: "out".to_owned(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: Vec::new(),
                budget: crate::DEFAULT_BUDGET,
            },
            structs: vec![
                StructDef {
                    name: "Float2".to_owned(),
                    fields: vec![
                        Field {
                            name: "0".to_owned(),
                            ty: Type::Float,
                        },
                        Field {
                            name: "1".to_owned(),
                            ty: Type::Float,
                        },
                    ],
                    element: Some(Type::Float),
                },
                StructDef {
                    name: "Pair".to_owned(),
                    fields: vec![
                        Field {
                            name: "a".to_owned(),
                            ty: Type::Float,
                        },
                        Field {
                            name: "arr".to_owned(),
                            ty: arr_ty,
                        },
                    ],
                    element: None,
                },
            ],
            functions: vec![Function {
                name: "helper".to_owned(),
                args: vec![Type::Float],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Arg(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Intrinsic(Intrinsic::Sin, vec![ValueId(0)]),
                    },
                ],
                results: vec![ValueId(1)],
                bindings: vec![(ValueId(1), "s".to_owned())],
            }],
            entry: Function {
                name: "entry".to_owned(),
                args: Vec::new(),
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Int,
                        op: Op::Lane,
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Part {
                            input: 0,
                            at: Some(ValueId(0)),
                            path: vec![Step::Field(1), Step::Index(ValueId(1))],
                        },
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Exchange(ValueId(2), ValueId(0)),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Bool,
                        op: Op::Binary(BinaryOp::Greater, ValueId(0), ValueId(1)),
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: Type::Float,
                        op: Op::If {
                            condition: ValueId(4),
                            then: Block {
                                body: vec![Instruction {
                                    id: ValueId(6),
                                    ty: Type::Float,
                                    op: Op::Call(0, vec![ValueId(3)]),
                                }],
                                result: ValueId(6),
                            },
                            otherwise: Block {
                                body: vec![Instruction {
                                    id: ValueId(7),
                                    ty: Type::Float,
                                    op: Op::Unary(UnaryOp::Neg, ValueId(3)),
                                }],
                                result: ValueId(7),
                            },
                        },
                    },
                    Instruction {
                        id: ValueId(8),
                        ty: Type::Float,
                        op: Op::Loop {
                            count: 4,
                            bound: Some(ValueId(1)),
                            init: ValueId(5),
                            until: Some(Block {
                                body: vec![Instruction {
                                    id: ValueId(9),
                                    ty: Type::Bool,
                                    op: Op::Const(Value::Bool(false)),
                                }],
                                result: ValueId(9),
                            }),
                            body: Block {
                                body: vec![
                                    Instruction {
                                        id: ValueId(10),
                                        ty: Type::Float,
                                        op: Op::Carried,
                                    },
                                    Instruction {
                                        id: ValueId(11),
                                        ty: Type::Int,
                                        op: Op::Index,
                                    },
                                    Instruction {
                                        id: ValueId(12),
                                        ty: Type::Float,
                                        op: Op::Intrinsic(Intrinsic::ToFloat, vec![ValueId(11)]),
                                    },
                                    Instruction {
                                        id: ValueId(13),
                                        ty: Type::Float,
                                        op: Op::Binary(BinaryOp::Add, ValueId(10), ValueId(12)),
                                    },
                                ],
                                result: ValueId(13),
                            },
                        },
                    },
                ],
                results: vec![ValueId(8)],
                bindings: vec![
                    (ValueId(2), "elem".to_owned()),
                    (ValueId(8), "total".to_owned()),
                ],
            },
            merge: None,
            init: None,
        };
        let validated = validate(module).unwrap();
        let bytes = encode_module(&validated);
        let decoded = decode_module(&bytes).unwrap();
        assert_eq!(*decoded, *validated);

        // Also verify `Mode::Reduce` with `merge`, `init`, `Match`, and `AtFiltered`.
        let mut red_caps = Capabilities::none();
        red_caps.insert(Capability::FieldRead);
        red_caps.insert(Capability::FieldWrite);
        let reduce_mod = Module {
            manifest: Manifest {
                id: KernelId::new("test.reduce_match", 1).unwrap(),
                mode: Mode::Reduce,
                requires: red_caps,
                inputs: vec![Port {
                    name: "img".to_owned(),
                    ty: PortType {
                        element: Type::Vec4,
                        shape: Shape::Grid,
                        schema: Schema::new(vec![
                            Scalar::Float,
                            Scalar::Float,
                            Scalar::Float,
                            Scalar::Float,
                        ]),
                    },
                }],
                params: Vec::new(),
                outputs: vec![Port {
                    name: "out".to_owned(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: Vec::new(),
                budget: crate::DEFAULT_BUDGET,
            },
            structs: Vec::new(),
            functions: Vec::new(),
            entry: Function {
                name: "entry".to_owned(),
                args: Vec::new(),
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Vec2,
                        op: Op::Const(Value::Vec2([0.5, 0.5])),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Vec4,
                        op: Op::AtFiltered {
                            input: 0,
                            at: ValueId(0),
                            repeat: true,
                            lod: Some(ValueId(1)),
                            grad: None,
                        },
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Extract(ValueId(2), 0),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(1)),
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: Type::Float,
                        op: Op::Match {
                            scrutinee: ValueId(4),
                            arms: vec![(
                                vec![0, 1],
                                Block {
                                    body: vec![Instruction {
                                        id: ValueId(6),
                                        ty: Type::Float,
                                        op: Op::Binary(BinaryOp::Add, ValueId(3), ValueId(1)),
                                    }],
                                    result: ValueId(6),
                                },
                            )],
                            otherwise: Block {
                                body: vec![Instruction {
                                    id: ValueId(7),
                                    ty: Type::Float,
                                    op: Op::Const(Value::Float(0.0)),
                                }],
                                result: ValueId(7),
                            },
                        },
                    },
                ],
                results: vec![ValueId(5)],
                bindings: vec![(ValueId(3), "r".to_owned())],
            },
            merge: Some(Function {
                name: "merge".to_owned(),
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
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Add, ValueId(0), ValueId(1)),
                    },
                ],
                results: vec![ValueId(2)],
                bindings: vec![(ValueId(2), "sum".to_owned())],
            }),
            init: None,
        };
        let validated_red = validate(reduce_mod).unwrap();
        let red_bytes = encode_module(&validated_red);
        let decoded_red = decode_module(&red_bytes).unwrap();
        assert_eq!(*decoded_red, *validated_red);

        // Also verify `Mode::Scan` with `memories` and `init`.
        let scan_mod = Module {
            manifest: Manifest {
                id: KernelId::new("test.scan_init", 1).unwrap(),
                mode: Mode::Scan,
                requires: red_caps,
                inputs: vec![
                    Port {
                        name: "src".to_owned(),
                        ty: PortType {
                            element: Type::Float,
                            shape: Shape::Rows,
                            schema: Schema::new(vec![Scalar::Float]),
                        },
                    },
                    Port {
                        name: "mem".to_owned(),
                        ty: PortType {
                            element: Type::Float,
                            shape: Shape::Rows,
                            schema: Schema::new(vec![Scalar::Float]),
                        },
                    },
                ],
                params: Vec::new(),
                outputs: vec![
                    Port {
                        name: "out".to_owned(),
                        ty: PortType {
                            element: Type::Float,
                            shape: Shape::Rows,
                            schema: Schema::new(vec![Scalar::Float]),
                        },
                    },
                    Port {
                        name: "mem".to_owned(),
                        ty: PortType {
                            element: Type::Float,
                            shape: Shape::Rows,
                            schema: Schema::new(vec![Scalar::Float]),
                        },
                    },
                ],
                memories: vec!["mem".to_owned()],
                budget: crate::DEFAULT_BUDGET,
            },
            structs: Vec::new(),
            functions: Vec::new(),
            entry: Function {
                name: "entry".to_owned(),
                args: Vec::new(),
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Sample(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(1.0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Add, ValueId(0), ValueId(1)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(0)),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Float,
                        op: Op::Put(1, ValueId(3), ValueId(2)),
                    },
                ],
                results: vec![ValueId(4)],
                bindings: vec![(ValueId(2), "next".to_owned())],
            },
            merge: None,
            init: Some(Function {
                name: "init".to_owned(),
                args: Vec::new(),
                body: vec![Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(0.0)),
                }],
                results: vec![ValueId(0)],
                bindings: vec![(ValueId(0), "zero".to_owned())],
            }),
        };
        let validated_scan = validate(scan_mod).unwrap();
        let scan_bytes = encode_module(&validated_scan);
        let decoded_scan = decode_module(&scan_bytes).unwrap();
        assert_eq!(*decoded_scan, *validated_scan);
    }

    #[test]
    fn rejects_truncated_tampered_and_stale_format_bytes() {
        let m = sample_module();
        let bytes = encode_module(&m);

        let mut truncated = bytes.clone();
        truncated.pop();
        assert!(decode_module(&truncated).is_err());

        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(decode_module(&trailing).is_err());

        let mut old_ver = bytes;
        old_ver[MAGIC.len()] = 1;
        assert!(decode_module(&old_ver).is_err());

        assert!(decode_module(b"NOTENTELECHY").is_err());
    }
}
