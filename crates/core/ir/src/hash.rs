//! Content-addressed semantic identity for Entelechy IR modules.
//!
//! [`semantic_hash`] computes a SHA-256 digest ([`IrHash`]) over the
//! alpha-canonicalized mathematical structure of a [`Module`]. Two Kernels
//! that express the exact same computation over the same types, schemas,
//! encodings, mode, capabilities, defaults, and work budget produce the same
//! `IrHash` regardless of:
//! - [`crate::KernelId`] (name and version)
//! - comments, formatting, and source text
//! - local `let` binding names ([`Function::bindings`])
//! - port names and parameter names
//! - struct names, field names, and struct declaration order
//! - helper function names, declaration order, and unreachable helpers/structs
//! - `match` arm ordering
//!
//! The implementation is self-contained (zero external dependencies) so
//! `entelechy-ir` preserves its core dependency boundary.

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use crate::{
    ABI_VERSION, BinaryOp, Block, Capability, Combine, Encoding, Function, IR_VERSION, Instruction,
    Intrinsic, Mode, Module, Op, Port, Scalar, Shape, Step, Type, UnaryOp, Value, ValueId,
};

/// Domain separator baked into every semantic IR digest.
const SEMANTIC_TAG: &[u8] = b"entelechy.ir.semantic.v1\0";

/// 256-bit content-addressed semantic identity of an Entelechy IR module.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IrHash([u8; 32]);

impl IrHash {
    /// Builds a hash directly from its 32 SHA-256 digest bytes.
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Raw 32-byte SHA-256 digest.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Abbreviated 12-character lowercase hexadecimal prefix for compact display.
    pub fn short(&self) -> String {
        let mut out = String::with_capacity(12);
        for &byte in &self.0[..6] {
            use fmt::Write;
            let _ = write!(out, "{byte:02x}");
        }
        out
    }

    /// Full 64-character lowercase hexadecimal representation.
    pub fn to_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for &byte in &self.0 {
            use fmt::Write;
            let _ = write!(out, "{byte:02x}");
        }
        out
    }

    /// Parses a 64-character hexadecimal string into an [`IrHash`].
    pub fn from_hex(hex: &str) -> Option<Self> {
        let bytes = hex.as_bytes();
        if bytes.len() != 64 {
            return None;
        }
        let mut out = [0u8; 32];
        for (i, slot) in out.iter_mut().enumerate() {
            let hi = hex_nibble(bytes[i * 2])?;
            let lo = hex_nibble(bytes[i * 2 + 1])?;
            *slot = (hi << 4) | lo;
        }
        Some(Self(out))
    }
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

impl fmt::Display for IrHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for &byte in &self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for IrHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "IrHash({})", self.short())
    }
}

/// The text is not a valid 64-character hexadecimal [`IrHash`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvalidIrHash(pub String);

impl fmt::Display for InvalidIrHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "`{}` is not a 64-character hexadecimal IrHash", self.0)
    }
}

impl std::error::Error for InvalidIrHash {}

impl FromStr for IrHash {
    type Err = InvalidIrHash;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_hex(s).ok_or_else(|| InvalidIrHash(s.to_owned()))
    }
}

/// Computes the alpha-canonical semantic SHA-256 digest of `module`.
pub fn semantic_hash(module: &Module) -> IrHash {
    let mut canon = Canonicalizer::new(module);
    canon.discover();
    canon.finish()
}

struct Canonicalizer<'a> {
    module: &'a Module,
    struct_map: Vec<Option<u32>>,
    canonical_structs: Vec<usize>,
    fn_map: Vec<Option<u32>>,
    canonical_fns: Vec<usize>,
}

impl<'a> Canonicalizer<'a> {
    fn new(module: &'a Module) -> Self {
        Self {
            module,
            struct_map: vec![None; module.structs.len()],
            canonical_structs: Vec::new(),
            fn_map: vec![None; module.functions.len()],
            canonical_fns: Vec::new(),
        }
    }

    fn discover(&mut self) {
        for port in &self.module.manifest.inputs {
            self.intern_type(port.ty.element);
        }
        for param in &self.module.manifest.params {
            self.intern_type(param.ty);
        }
        for port in &self.module.manifest.outputs {
            self.intern_type(port.ty.element);
        }
        self.discover_function(&self.module.entry);
        if let Some(merge) = &self.module.merge {
            self.discover_function(merge);
        }
        if let Some(init) = &self.module.init {
            self.discover_function(init);
        }
    }

    fn intern_type(&mut self, ty: Type) {
        if let Type::Struct(index) = ty {
            let idx = index as usize;
            if idx >= self.struct_map.len() || self.struct_map[idx].is_some() {
                return;
            }
            let assigned = self.canonical_structs.len() as u32;
            self.struct_map[idx] = Some(assigned);
            self.canonical_structs.push(idx);
            let def = &self.module.structs[idx];
            if let Some(element) = def.element {
                self.intern_type(element);
            }
            for field in &def.fields {
                self.intern_type(field.ty);
            }
        }
    }

    fn intern_fn(&mut self, index: u32) {
        let idx = index as usize;
        if idx >= self.fn_map.len() || self.fn_map[idx].is_some() {
            return;
        }
        let assigned = self.canonical_fns.len() as u32;
        self.fn_map[idx] = Some(assigned);
        self.canonical_fns.push(idx);
        let func = &self.module.functions[idx];
        self.discover_function(func);
    }

    fn discover_function(&mut self, function: &Function) {
        for &arg in &function.args {
            self.intern_type(arg);
        }
        self.discover_instructions(&function.body);
    }

    fn discover_instructions(&mut self, instructions: &[Instruction]) {
        for inst in instructions {
            self.intern_type(inst.ty);
            match &inst.op {
                Op::Call(callee, _) => self.intern_fn(*callee),
                Op::Match {
                    arms, otherwise, ..
                } => {
                    for (_, block) in canonical_match_arms(arms) {
                        self.discover_instructions(&block.body);
                    }
                    self.discover_instructions(&otherwise.body);
                }
                _ => {
                    inst.op.for_each_block(|block| {
                        self.discover_instructions(&block.body);
                    });
                }
            }
        }
    }

    fn finish(self) -> IrHash {
        let mut h = Sha256::new();
        h.update(SEMANTIC_TAG);
        h.u32(IR_VERSION);
        h.u32(ABI_VERSION);

        // Manifest: erase `id`, port names, parameter names, and memory names.
        let m = &self.module.manifest;
        hash_mode(&mut h, m.mode);
        let mut cap_mask = 0u64;
        for (bit, &cap) in Capability::ALL.iter().enumerate() {
            if m.requires.contains(cap) {
                cap_mask |= 1u64 << bit;
            }
        }
        h.u64(cap_mask);
        h.u32(m.budget);
        h.u32(m.memories.len() as u32);

        h.u32(m.inputs.len() as u32);
        for port in &m.inputs {
            self.hash_port(&mut h, port);
        }

        h.u32(m.params.len() as u32);
        for param in &m.params {
            self.hash_type(&mut h, param.ty);
            hash_value(&mut h, &param.default);
        }

        h.u32(m.outputs.len() as u32);
        for port in &m.outputs {
            self.hash_port(&mut h, port);
        }

        // Canonicalized reachable structs (names erased).
        h.u32(self.canonical_structs.len() as u32);
        for &idx in &self.canonical_structs {
            let def = &self.module.structs[idx];
            match def.element {
                None => h.u8(0),
                Some(element) => {
                    h.u8(1);
                    self.hash_type(&mut h, element);
                }
            }
            h.u32(def.fields.len() as u32);
            for field in &def.fields {
                self.hash_type(&mut h, field.ty);
            }
        }

        // Canonicalized reachable helper functions (names and bindings erased).
        h.u32(self.canonical_fns.len() as u32);
        for &idx in &self.canonical_fns {
            self.hash_function(&mut h, &self.module.functions[idx]);
        }

        self.hash_function(&mut h, &self.module.entry);
        match &self.module.merge {
            None => h.u8(0),
            Some(merge) => {
                h.u8(1);
                self.hash_function(&mut h, merge);
            }
        }
        match &self.module.init {
            None => h.u8(0),
            Some(init) => {
                h.u8(1);
                self.hash_function(&mut h, init);
            }
        }

        IrHash(h.finalize())
    }

    fn hash_port(&self, h: &mut Sha256, port: &Port) {
        self.hash_type(h, port.ty.element);
        hash_shape(h, port.ty.shape);
        let scalars = port.ty.schema.scalars();
        let encodings = port.ty.schema.encodings();
        h.u32(scalars.len() as u32);
        for (&scalar, &encoding) in scalars.iter().zip(encodings.iter()) {
            hash_scalar(h, scalar);
            hash_encoding(h, encoding);
        }
    }

    fn hash_type(&self, h: &mut Sha256, ty: Type) {
        match ty {
            Type::Scalar(s) => {
                h.u8(0);
                hash_scalar(h, s);
            }
            Type::Vector(s, n) => {
                h.u8(1);
                hash_scalar(h, s);
                h.u8(n);
            }
            Type::Matrix(s, n) => {
                h.u8(2);
                hash_scalar(h, s);
                h.u8(n);
            }
            Type::Struct(idx) => {
                h.u8(3);
                let canon = self
                    .struct_map
                    .get(idx as usize)
                    .and_then(|&slot| slot)
                    .unwrap_or(idx);
                h.u32(canon);
            }
        }
    }

    fn hash_function(&self, h: &mut Sha256, function: &Function) {
        h.u32(function.args.len() as u32);
        for &arg in &function.args {
            self.hash_type(h, arg);
        }
        let mut vals = ValueMap::default();
        self.hash_instructions(h, &function.body, &mut vals);
        h.u32(function.results.len() as u32);
        for &result in &function.results {
            h.u32(vals.resolve(result));
        }
    }

    fn hash_block(&self, h: &mut Sha256, block: &Block, vals: &mut ValueMap) {
        self.hash_instructions(h, &block.body, vals);
        h.u32(vals.resolve(block.result));
    }

    fn hash_instructions(&self, h: &mut Sha256, instructions: &[Instruction], vals: &mut ValueMap) {
        h.u32(instructions.len() as u32);
        for inst in instructions {
            let canon_id = vals.define(inst.id);
            h.u32(canon_id);
            self.hash_type(h, inst.ty);
            self.hash_op(h, &inst.op, vals);
        }
    }

    fn hash_op(&self, h: &mut Sha256, op: &Op, vals: &mut ValueMap) {
        match op {
            Op::Const(value) => {
                h.u8(1);
                hash_value(h, value);
            }
            Op::Param(idx) => {
                h.u8(2);
                h.u32(*idx);
            }
            Op::Arg(idx) => {
                h.u8(3);
                h.u32(*idx);
            }
            Op::Unary(uop, a) => {
                h.u8(4);
                hash_unary(h, *uop);
                h.u32(vals.resolve(*a));
            }
            Op::Binary(bop, a, b) => {
                h.u8(5);
                hash_binary(h, *bop);
                h.u32(vals.resolve(*a));
                h.u32(vals.resolve(*b));
            }
            Op::Construct(parts) => {
                h.u8(6);
                h.u32(parts.len() as u32);
                for &part in parts {
                    h.u32(vals.resolve(part));
                }
            }
            Op::Extract(src, field) => {
                h.u8(7);
                h.u32(vals.resolve(*src));
                h.u32(*field);
            }
            Op::Subscript(arr, idx) => {
                h.u8(8);
                h.u32(vals.resolve(*arr));
                h.u32(vals.resolve(*idx));
            }
            Op::Call(callee, args) => {
                h.u8(9);
                let canon_fn = self
                    .fn_map
                    .get(*callee as usize)
                    .and_then(|&slot| slot)
                    .unwrap_or(*callee);
                h.u32(canon_fn);
                h.u32(args.len() as u32);
                for &arg in args {
                    h.u32(vals.resolve(arg));
                }
            }
            Op::Intrinsic(intr, args) => {
                h.u8(10);
                hash_intrinsic(h, *intr);
                h.u32(args.len() as u32);
                for &arg in args {
                    h.u32(vals.resolve(arg));
                }
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                h.u8(11);
                h.u32(vals.resolve(*condition));
                self.hash_block(h, then, vals);
                self.hash_block(h, otherwise, vals);
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                h.u8(12);
                h.u32(vals.resolve(*scrutinee));
                let sorted = canonical_match_arms(arms);
                h.u32(sorted.len() as u32);
                for (keys, block) in sorted {
                    h.u32(keys.len() as u32);
                    for k in keys {
                        h.i32(k);
                    }
                    self.hash_block(h, block, vals);
                }
                self.hash_block(h, otherwise, vals);
            }
            Op::Loop {
                count,
                bound,
                init,
                until,
                body,
            } => {
                h.u8(13);
                h.u32(*count);
                match bound {
                    None => h.u8(0),
                    Some(v) => {
                        h.u8(1);
                        h.u32(vals.resolve(*v));
                    }
                }
                h.u32(vals.resolve(*init));
                match until {
                    None => h.u8(0),
                    Some(block) => {
                        h.u8(1);
                        self.hash_block(h, block, vals);
                    }
                }
                self.hash_block(h, body, vals);
            }
            Op::Each { count, body } => {
                h.u8(14);
                h.u32(*count);
                self.hash_block(h, body, vals);
            }
            Op::Carried => h.u8(15),
            Op::Index => h.u8(16),
            Op::Coord => h.u8(17),
            Op::Domain => h.u8(18),
            Op::Time => h.u8(19),
            Op::Clock => h.u8(20),
            Op::Rate => h.u8(21),
            Op::Queued => h.u8(22),
            Op::Pointer => h.u8(23),
            Op::PointerDown => h.u8(24),
            Op::Button(v) => {
                h.u8(25);
                h.u32(vals.resolve(*v));
            }
            Op::Wheel => h.u8(26),
            Op::Pads => h.u8(27),
            Op::Stick(v) => {
                h.u8(28);
                h.u32(vals.resolve(*v));
            }
            Op::Window => h.u8(29),
            Op::Scale => h.u8(30),
            Op::Key(v) => {
                h.u8(31);
                h.u32(vals.resolve(*v));
            }
            Op::Typed(v) => {
                h.u8(32);
                h.u32(vals.resolve(*v));
            }
            Op::Element => h.u8(33),
            Op::Lane => h.u8(34),
            Op::Exchange(value, lane) => {
                h.u8(35);
                h.u32(vals.resolve(*value));
                h.u32(vals.resolve(*lane));
            }
            Op::Sample(input) => {
                h.u8(36);
                h.u32(*input);
            }
            Op::At(input, at) => {
                h.u8(37);
                h.u32(*input);
                h.u32(vals.resolve(*at));
            }
            Op::Part { input, at, path } => {
                h.u8(38);
                h.u32(*input);
                match at {
                    None => h.u8(0),
                    Some(v) => {
                        h.u8(1);
                        h.u32(vals.resolve(*v));
                    }
                }
                h.u32(path.len() as u32);
                for step in path {
                    match step {
                        Step::Field(k) => {
                            h.u8(0);
                            h.u32(*k);
                        }
                        Step::Index(v) => {
                            h.u8(1);
                            h.u32(vals.resolve(*v));
                        }
                    }
                }
            }
            Op::AtLinear(input, at) => {
                h.u8(39);
                h.u32(*input);
                h.u32(vals.resolve(*at));
            }
            Op::AtFiltered {
                input,
                at,
                repeat,
                lod,
                grad,
            } => {
                h.u8(40);
                h.u32(*input);
                h.u32(vals.resolve(*at));
                h.u8(u8::from(*repeat));
                match lod {
                    None => h.u8(0),
                    Some(v) => {
                        h.u8(1);
                        h.u32(vals.resolve(*v));
                    }
                }
                match grad {
                    None => h.u8(0),
                    Some((dx, dy)) => {
                        h.u8(1);
                        h.u32(vals.resolve(*dx));
                        h.u32(vals.resolve(*dy));
                    }
                }
            }
            Op::Count(input) => {
                h.u8(41);
                h.u32(*input);
            }
            Op::Size(input) => {
                h.u8(42);
                h.u32(*input);
            }
            Op::Put(memory, address, value) => {
                h.u8(43);
                h.u32(*memory);
                h.u32(vals.resolve(*address));
                h.u32(vals.resolve(*value));
            }
            Op::Emit(pair) => {
                h.u8(44);
                h.u32(vals.resolve(*pair));
            }
            Op::Spend(counted) => {
                h.u8(45);
                h.u32(vals.resolve(*counted));
            }
            Op::Look => h.u8(46),
            Op::Lanes { body } => {
                h.u8(47);
                self.hash_block(h, body, vals);
            }
            Op::Meet(given) => {
                h.u8(48);
                match given {
                    None => h.u8(0),
                    Some(v) => {
                        h.u8(1);
                        h.u32(vals.resolve(*v));
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct ValueMap {
    next: u32,
    map: HashMap<u32, u32>,
}

impl ValueMap {
    fn define(&mut self, id: ValueId) -> u32 {
        let canon = self.next;
        self.next += 1;
        self.map.insert(id.0, canon);
        canon
    }

    fn resolve(&self, id: ValueId) -> u32 {
        self.map.get(&id.0).copied().unwrap_or(id.0)
    }
}

fn canonical_match_arms(arms: &[(Vec<i32>, Block)]) -> Vec<(Vec<i32>, &Block)> {
    let mut sorted: Vec<(Vec<i32>, &Block)> = arms
        .iter()
        .map(|(keys, block)| {
            let mut ks = keys.clone();
            ks.sort_unstable();
            (ks, block)
        })
        .collect();
    sorted.sort_by(|(a, _), (b, _)| a.cmp(b));
    sorted
}

fn hash_mode(h: &mut Sha256, mode: Mode) {
    match mode {
        Mode::Map => h.u8(0),
        Mode::Reduce => h.u8(1),
        Mode::Scan => h.u8(2),
        Mode::Scatter { base, combine } => {
            h.u8(3);
            h.u32(base);
            hash_combine(h, combine);
        }
        Mode::Prefix { combine } => {
            h.u8(4);
            hash_combine(h, combine);
        }
        Mode::Group { size } => {
            h.u8(5);
            h.u32(size);
        }
    }
}

fn hash_combine(h: &mut Sha256, combine: Combine) {
    h.u8(match combine {
        Combine::Sum => 0,
        Combine::Min => 1,
        Combine::Max => 2,
        Combine::Last => 3,
    });
}

fn hash_shape(h: &mut Sha256, shape: Shape) {
    h.u8(match shape {
        Shape::Rows => 0,
        Shape::Grid => 1,
        Shape::Volume => 2,
    });
}

fn hash_scalar(h: &mut Sha256, scalar: Scalar) {
    h.u8(match scalar {
        Scalar::Float => 0,
        Scalar::Int => 1,
        Scalar::Bool => 2,
        Scalar::Double => 3,
        Scalar::Long => 4,
    });
}

fn hash_encoding(h: &mut Sha256, encoding: Encoding) {
    h.u8(match encoding {
        Encoding::Word => 0,
        Encoding::F16 => 1,
        Encoding::Unorm8 => 2,
        Encoding::Snorm8 => 3,
        Encoding::Unorm16 => 4,
        Encoding::U8 => 5,
        Encoding::I8 => 6,
        Encoding::U16 => 7,
        Encoding::I16 => 8,
    });
}

fn hash_unary(h: &mut Sha256, op: UnaryOp) {
    h.u8(match op {
        UnaryOp::Neg => 0,
        UnaryOp::Not => 1,
    });
}

fn hash_binary(h: &mut Sha256, op: BinaryOp) {
    h.u8(match op {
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
    });
}

fn hash_intrinsic(h: &mut Sha256, intrinsic: Intrinsic) {
    h.u8(match intrinsic {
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
    });
}

fn hash_value(h: &mut Sha256, value: &Value) {
    match value {
        Value::Float(v) => {
            h.u8(0);
            h.u32(v.to_bits());
        }
        Value::Int(v) => {
            h.u8(1);
            h.i32(*v);
        }
        Value::Bool(v) => {
            h.u8(2);
            h.u8(u8::from(*v));
        }
        Value::Vec2(v) => {
            h.u8(3);
            for x in v {
                h.u32(x.to_bits());
            }
        }
        Value::Vec3(v) => {
            h.u8(4);
            for x in v {
                h.u32(x.to_bits());
            }
        }
        Value::Vec4(v) => {
            h.u8(5);
            for x in v {
                h.u32(x.to_bits());
            }
        }
        Value::IVec2(v) => {
            h.u8(6);
            for x in v {
                h.i32(*x);
            }
        }
        Value::IVec3(v) => {
            h.u8(7);
            for x in v {
                h.i32(*x);
            }
        }
        Value::IVec4(v) => {
            h.u8(8);
            for x in v {
                h.i32(*x);
            }
        }
        Value::Mat2(v) => {
            h.u8(9);
            for x in v {
                h.u32(x.to_bits());
            }
        }
        Value::Mat3(v) => {
            h.u8(10);
            for x in v.iter() {
                h.u32(x.to_bits());
            }
        }
        Value::Mat4(v) => {
            h.u8(11);
            for x in v.iter() {
                h.u32(x.to_bits());
            }
        }
        Value::Double(v) => {
            h.u8(12);
            h.u64(v.to_bits());
        }
        Value::Long(v) => {
            h.u8(13);
            h.u64(*v as u64);
        }
        Value::DVec2(v) => {
            h.u8(14);
            for x in v {
                h.u64(x.to_bits());
            }
        }
        Value::DVec3(v) => {
            h.u8(15);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::DVec4(v) => {
            h.u8(16);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::LVec2(v) => {
            h.u8(17);
            for x in v {
                h.u64(*x as u64);
            }
        }
        Value::LVec3(v) => {
            h.u8(18);
            for x in v.iter() {
                h.u64(*x as u64);
            }
        }
        Value::DMat2(v) => {
            h.u8(19);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::DMat3(v) => {
            h.u8(20);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::DMat4(v) => {
            h.u8(21);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::Record(fields) => {
            h.u8(22);
            h.u32(fields.len() as u32);
            for field in fields {
                hash_value(h, field);
            }
        }
    }
}

/// Self-contained FIPS 180-4 SHA-256 streaming hasher (zero external dependencies).
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    bit_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Initial SHA-256 state.
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            bit_len: 0,
        }
    }

    /// Feeds arbitrary bytes into the digest.
    pub fn update(&mut self, mut input: &[u8]) {
        self.bit_len = self.bit_len.wrapping_add((input.len() as u64) * 8);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if input.len() < need {
                self.buf[self.buf_len..self.buf_len + input.len()].copy_from_slice(input);
                self.buf_len += input.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&input[..need]);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
            input = &input[need..];
        }
        while input.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&input[..64]);
            self.compress(&block);
            input = &input[64..];
        }
        if !input.is_empty() {
            self.buf[..input.len()].copy_from_slice(input);
            self.buf_len = input.len();
        }
    }

    /// Feeds a single byte.
    pub fn u8(&mut self, v: u8) {
        self.update(&[v]);
    }

    /// Feeds a 32-bit unsigned integer (little-endian).
    pub fn u32(&mut self, v: u32) {
        self.update(&v.to_le_bytes());
    }

    /// Feeds a 32-bit signed integer (little-endian).
    pub fn i32(&mut self, v: i32) {
        self.update(&v.to_le_bytes());
    }

    /// Feeds a 64-bit unsigned integer (little-endian).
    pub fn u64(&mut self, v: u64) {
        self.update(&v.to_le_bytes());
    }

    /// Finalizes the digest and returns the 32-byte SHA-256 hash.
    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.bit_len;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a_2f98,
            0x7137_4491,
            0xb5c0_fbcf,
            0xe9b5_dba5,
            0x3956_c25b,
            0x59f1_11f1,
            0x923f_82a4,
            0xab1c_5ed5,
            0xd807_aa98,
            0x1283_5b01,
            0x2431_85be,
            0x550c_7dc3,
            0x72be_5d74,
            0x80de_b1fe,
            0x9bdc_06a7,
            0xc19b_f174,
            0xe49b_69c1,
            0xefbe_4786,
            0x0fc1_9dc6,
            0x240c_a1cc,
            0x2de9_2c6f,
            0x4a74_84aa,
            0x5cb0_a9dc,
            0x76f9_88da,
            0x983e_5152,
            0xa831_c66d,
            0xb003_27c8,
            0xbf59_7fc7,
            0xc6e0_0bf3,
            0xd5a7_9147,
            0x06ca_6351,
            0x1429_2967,
            0x27b7_0a85,
            0x2e1b_2138,
            0x4d2c_6dfc,
            0x5338_0d13,
            0x650a_7354,
            0x766a_0abb,
            0x81c2_c92e,
            0x9272_2c85,
            0xa2bf_e8a1,
            0xa81a_664b,
            0xc24b_8b70,
            0xc76c_51a3,
            0xd192_e819,
            0xd699_0624,
            0xf40e_3585,
            0x106a_a070,
            0x19a4_c116,
            0x1e37_6c08,
            0x2748_774c,
            0x34b0_bcb5,
            0x391c_0cb3,
            0x4ed8_aa4a,
            0x5b9c_ca4f,
            0x682e_6ff3,
            0x748f_82ee,
            0x78a5_636f,
            0x84c8_7814,
            0x8cc7_0208,
            0x90be_fffa,
            0xa450_6ceb,
            0xbef9_a3f7,
            0xc671_78f2,
        ];
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Capabilities, DEFAULT_BUDGET, Field, KernelId, Manifest, Param, PortType, Schema,
        StructDef, validate,
    };

    fn hex_of(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            use fmt::Write;
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            hex_of(&Sha256::new().finalize()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            hex_of(&h.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut h = Sha256::new();
        h.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            hex_of(&h.finalize()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn ir_hash_round_trips_through_hex_and_short() {
        let bytes = Sha256::new().finalize();
        let hash = IrHash::from_bytes(bytes);
        let full = hash.to_string();
        assert_eq!(full.len(), 64);
        assert_eq!(hash.short(), &full[..12]);
        assert_eq!(full.parse::<IrHash>(), Ok(hash));
        assert!(IrHash::from_hex("deadbeef").is_none());
    }

    struct SampleCfg<'a> {
        id: &'a str,
        port_in: &'a str,
        port_out: &'a str,
        param_name: &'a str,
        swap_structs: bool,
        swap_helpers: bool,
        extra_unused: bool,
        scale_default: f32,
    }

    fn sample_module(cfg: SampleCfg<'_>) -> Module {
        let SampleCfg {
            id,
            port_in,
            port_out,
            param_name,
            swap_structs,
            swap_helpers,
            extra_unused,
            scale_default,
        } = cfg;
        let pair_a = StructDef::record(
            if swap_structs { "RenPair" } else { "Pair" },
            vec![
                Field {
                    name: if swap_structs { "p".into() } else { "x".into() },
                    ty: Type::Float,
                },
                Field {
                    name: if swap_structs { "q".into() } else { "y".into() },
                    ty: Type::Float,
                },
            ],
        );
        let unused_struct = StructDef::record(
            "Unused",
            vec![Field {
                name: "u".into(),
                ty: Type::Int,
            }],
        );
        let (structs, pair_idx) = if swap_structs && extra_unused {
            (vec![unused_struct, pair_a], 1u32)
        } else if extra_unused {
            (vec![pair_a, unused_struct], 0u32)
        } else {
            (vec![pair_a], 0u32)
        };

        let helper_add = Function {
            name: if swap_helpers {
                "sum_fn".into()
            } else {
                "add_one".into()
            },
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
                    op: Op::Const(Value::Float(1.0)),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Add, ValueId(0), ValueId(1)),
                },
            ],
            results: vec![ValueId(2)],
            bindings: vec![(
                ValueId(2),
                if swap_helpers {
                    "r".into()
                } else {
                    "out".into()
                },
            )],
        };
        let helper_dead = Function {
            name: "dead_helper".into(),
            args: vec![Type::Float],
            body: vec![Instruction {
                id: ValueId(0),
                ty: Type::Float,
                op: Op::Arg(0),
            }],
            results: vec![ValueId(0)],
            bindings: vec![],
        };
        let (functions, add_idx) = if swap_helpers && extra_unused {
            (vec![helper_dead, helper_add], 1u32)
        } else if extra_unused {
            (vec![helper_add, helper_dead], 0u32)
        } else {
            (vec![helper_add], 0u32)
        };

        let entry = Function {
            name: "entry".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Sample(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Call(add_idx, vec![ValueId(0)]),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Struct(pair_idx),
                    op: Op::Construct(vec![ValueId(2), ValueId(1)]),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(3), 0),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(3), 1),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(4), ValueId(5)),
                },
            ],
            results: vec![ValueId(6)],
            bindings: vec![(
                ValueId(6),
                if swap_structs {
                    "renamed_local".into()
                } else {
                    "scaled".into()
                },
            )],
        };

        let mut requires = Capabilities::default();
        requires.insert(Capability::FieldRead);
        requires.insert(Capability::FieldWrite);

        Module {
            manifest: Manifest {
                id: id.parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires,
                inputs: vec![Port {
                    name: port_in.into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                params: vec![Param {
                    name: param_name.into(),
                    ty: Type::Float,
                    default: Value::Float(scale_default),
                }],
                outputs: vec![Port {
                    name: port_out.into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs,
            functions,
            entry,
            merge: None,
            init: None,
        }
    }

    #[test]
    fn semantic_hash_is_alpha_invariant_and_semantically_sensitive() {
        let a = validate(sample_module(SampleCfg {
            id: "alice.law@1",
            port_in: "src",
            port_out: "dst",
            param_name: "gain",
            swap_structs: false,
            swap_helpers: false,
            extra_unused: false,
            scale_default: 2.0,
        }))
        .unwrap();
        let b = validate(sample_module(SampleCfg {
            id: "bob.equivalent@9",
            port_in: "input_field",
            port_out: "result",
            param_name: "scale_factor",
            swap_structs: true,
            swap_helpers: true,
            extra_unused: true,
            scale_default: 2.0,
        }))
        .unwrap();
        assert_eq!(a.semantic_hash(), b.semantic_hash());

        // Changing a parameter default changes the semantic hash.
        let different_default = validate(sample_module(SampleCfg {
            id: "alice.law@1",
            port_in: "src",
            port_out: "dst",
            param_name: "gain",
            swap_structs: false,
            swap_helpers: false,
            extra_unused: false,
            scale_default: 3.0,
        }))
        .unwrap();
        assert_ne!(a.semantic_hash(), different_default.semantic_hash());

        // Changing the work budget changes the semantic hash.
        let mut different_budget = sample_module(SampleCfg {
            id: "alice.law@1",
            port_in: "src",
            port_out: "dst",
            param_name: "gain",
            swap_structs: false,
            swap_helpers: false,
            extra_unused: false,
            scale_default: 2.0,
        });
        different_budget.manifest.budget = 1024;
        let different_budget = validate(different_budget).unwrap();
        assert_ne!(a.semantic_hash(), different_budget.semantic_hash());
    }
}
