//! From validated IR to compact 16-byte flat bytecode: compiled once per
//! module preparation using IR interval safety proofs, O(1) match jump/lookup
//! tables, immediate-operand folding, and specialized field/memory opcodes.

use std::collections::HashMap;

use entelechy_abi::{Domain, Invocation, Scope, Shape, Type};
use entelechy_ir::proof::FunctionSafety;
use entelechy_ir::{
    BinaryOp, Block, Function, Instruction, Intrinsic, Op as IrOp, UnaryOp, Validated, ValueId,
};

use crate::{ArithmeticError, ExecutionError};

use super::code::*;

/// An input the scope lent for the execution.
pub(super) struct InputView<'s> {
    /// The Field's memory as kept.
    pub(super) words: &'s [u32],
    pub(crate) domain: Domain,
    /// The Kernel's words per element.
    pub(super) stride: usize,
    /// The layout when it keeps scalars narrower than a word: reads widen
    /// through it and writes narrow. `None` holds the Kernel's words.
    pub(super) narrow: Option<entelechy_abi::Schema>,
    /// Borrowed Host FieldData for cached mipmap pyramid sampling.
    pub(super) field: &'s entelechy_abi::FieldData,
}

impl InputView<'_> {
    /// Scalars `first..first + n` of element `index`, as the Kernel's
    /// words, from `words` (the view's memory or a working copy of it).
    #[inline]
    pub(super) fn read(&self, words: &[u32], index: usize, first: usize, out: &mut [u32]) {
        match &self.narrow {
            None => {
                let start = index * self.stride + first;
                out.copy_from_slice(&words[start..start + out.len()]);
            }
            Some(schema) => {
                for (k, slot) in out.iter_mut().enumerate() {
                    *slot = schema.load(words, index, first + k);
                }
            }
        }
    }

    /// Reads one word (`first`) of element `index`.
    #[inline]
    pub(super) fn read1(&self, words: &[u32], index: usize, first: usize) -> u32 {
        match &self.narrow {
            None => words[index * self.stride + first],
            Some(schema) => schema.load(words, index, first),
        }
    }

    /// Writes the Kernel's words as element `index` of `words`, narrowed
    /// where the view keeps them narrow.
    #[inline]
    pub(super) fn write(&self, words: &mut [u32], index: usize, values: &[u32]) {
        match &self.narrow {
            None => {
                let start = index * self.stride;
                words[start..start + values.len()].copy_from_slice(values);
            }
            Some(schema) => {
                for (k, value) in values.iter().enumerate() {
                    schema.store(words, index, k, *value);
                }
            }
        }
    }
}

/// A module compiled for one invocation, shared by every thread that
/// runs it.
pub(crate) struct Program<'s> {
    /// The module's word code.
    pub(super) code: std::sync::Arc<Compiled>,
    pub(super) inputs: Vec<InputView<'s>>,
    /// Which inputs are memories, written by the steps of a scan.
    pub(super) memories: Vec<bool>,
    pub(super) params: Vec<u32>,
    /// The domain the entry maps over: the output's, or the first input's
    /// for a reduction or a scan.
    pub(crate) domain: Domain,
    pub(super) context: entelechy_abi::Context,
    /// The loop iterations an element may run, when the module's worst
    /// case can exceed it; `None` runs uncounted.
    pub(super) budget: Option<u32>,
    /// The run's total that every thread hands its blocks to, when the
    /// module counts.
    pub(super) run: Option<entelechy_rules::Run>,
}

impl Program<'_> {
    /// The run's verdict once every element has handed in its work: the
    /// failure when the elements together exceeded the Host's bound.
    pub(crate) fn outcome(&self) -> Result<(), ExecutionError> {
        self.run
            .as_ref()
            .map_or(Ok(()), entelechy_rules::Run::outcome)
    }
}

/// A module compiled to flat bytecode: the part constant across executions.
pub struct Compiled {
    pub(super) functions: Vec<Code>,
    pub(super) entry: Code,
    pub(super) merge: Option<Code>,
    pub(super) init: Option<Code>,
}

/// What every function's compilation shares.
pub(super) struct Shared {
    pub(super) structs: Vec<StructLayout>,
    pub(super) param_at: Vec<usize>,
    /// The module's struct table, which element paths resolve against.
    pub(super) records: Vec<entelechy_ir::StructDef>,
    /// What one element of each input is.
    pub(super) elements: Vec<Type>,
    /// Shape of each input (`Rows`, `Grid`, `Volume`).
    pub(super) input_shapes: Vec<Shape>,
    /// Words per element of each input.
    pub(super) input_words: Vec<usize>,
    /// Which inputs are mutable scan memories.
    pub(super) memories: Vec<bool>,
}

impl Shared {
    fn words_of(&self, ty: Type) -> usize {
        match ty {
            Type::Struct(index) => self.structs[index as usize].words,
            other => other.words().unwrap_or(1),
        }
    }
}

impl<'s> Program<'s> {
    /// Compiles `module` to flat bytecode, kept across executions.
    /// Set `for_trace = true` when compiling for [`crate::trace`] so every
    /// binding, `if` condition, and `match` scrutinee remains materialized.
    pub fn compile(module: &Validated, for_trace: bool) -> Compiled {
        let mut param_at = Vec::with_capacity(module.manifest.params.len());
        let mut at = 0;
        for param in &module.manifest.params {
            param_at.push(at);
            at += param.default.words().len();
        }
        let mut structs: Vec<StructLayout> = Vec::with_capacity(module.structs.len());
        for def in &module.structs {
            let mut field_offsets = Vec::with_capacity(def.fields.len());
            let mut words = 0;
            for field in &def.fields {
                field_offsets.push(words);
                words += match field.ty {
                    Type::Struct(index) => structs[index as usize].words,
                    other => other.words().unwrap_or(1),
                };
            }
            structs.push(StructLayout {
                words,
                field_offsets,
            });
        }
        let shared = Shared {
            structs,
            param_at,
            records: module.structs.clone(),
            elements: module
                .manifest
                .inputs
                .iter()
                .map(|port| port.element())
                .collect(),
            input_shapes: module
                .manifest
                .inputs
                .iter()
                .map(|port| port.ty.shape)
                .collect(),
            input_words: module
                .manifest
                .inputs
                .iter()
                .map(|port| port.ty.schema.value_words())
                .collect(),
            memories: module
                .manifest
                .inputs
                .iter()
                .map(|port| module.manifest.memories.contains(&port.name))
                .collect(),
        };
        let safety = entelechy_ir::proof::derive_safety_facts(module);
        let mut functions = Vec::with_capacity(module.functions.len());
        for (index, function) in module.functions.iter().enumerate() {
            let code =
                compile_function(&shared, function, &safety.functions[index], None, for_trace);
            functions.push(code);
        }
        let carry_ty = (module.manifest.mode == entelechy_ir::Mode::Scan)
            .then(|| module.manifest.outputs[0].element());
        let entry = compile_function(&shared, &module.entry, &safety.entry, carry_ty, for_trace);
        let merge = module
            .merge
            .as_ref()
            .map(|merge| compile_function(&shared, merge, &safety.merge, None, for_trace));
        let init = module
            .init
            .as_ref()
            .map(|init| compile_function(&shared, init, &safety.init, None, for_trace));
        Compiled {
            functions,
            entry,
            merge,
            init,
        }
    }

    /// Compiles `module` for tracing (`for_trace = true`) and binds `invocation`.
    pub(crate) fn new(
        module: &Validated,
        invocation: &Invocation,
        scope: &'s Scope<'_>,
        domain: Domain,
    ) -> Result<Self, ExecutionError> {
        Self::with(
            std::sync::Arc::new(Self::compile(module, true)),
            module,
            invocation,
            scope,
            domain,
        )
    }

    /// Binds `invocation` to code already compiled, borrowing its
    /// inputs from `scope`: the run's only Host access, through the
    /// scope's gate.
    pub(crate) fn with(
        code: std::sync::Arc<Compiled>,
        module: &Validated,
        invocation: &Invocation,
        scope: &'s Scope<'_>,
        domain: Domain,
    ) -> Result<Self, ExecutionError> {
        let mut inputs = Vec::with_capacity(invocation.inputs.len());
        for handle in &invocation.inputs {
            let field = scope.field_data(*handle)?;
            let schema = scope.schema(*handle)?;
            inputs.push(InputView {
                words: scope.storage(*handle)?,
                domain: scope.size(*handle)?,
                stride: schema.value_words(),
                narrow: (!schema.is_wide()).then_some(schema),
                field,
            });
        }
        let mut params = Vec::new();
        for value in &invocation.params {
            params.extend(value.words());
        }
        let memories = module
            .manifest
            .inputs
            .iter()
            .map(|port| module.manifest.memories.contains(&port.name))
            .collect();
        Ok(Self {
            code,
            inputs,
            memories,
            params,
            domain,
            context: invocation.context,
            budget: module.accounted().then_some(module.manifest.budget),
            run: module
                .accounted()
                .then(|| entelechy_rules::Run::new(scope.work())),
        })
    }
}

/// Previous adjacent multiply candidate for IEEE-exact mul-add fusion.
#[derive(Clone, Copy)]
enum PendingMul {
    Scalar { a: u32, b: u32 },
    Vec3 { a: u32, b: u32 },
    Vec3Scalar { v: u32, s: u32 },
    Vec4 { a: u32, b: u32 },
    Vec4Scalar { v: u32, s: u32 },
}

/// Previous adjacent comparison candidate for compare-and-branch fusion.
#[derive(Clone, Copy)]
enum PendingCmp {
    IEqImm { a: u32, imm: i32 },
    INeImm { a: u32, imm: i32 },
    ILtImm { a: u32, imm: i32 },
    IGeImm { a: u32, imm: i32 },
    ILt { a: u32, b: u32 },
    ILe { a: u32, b: u32 },
    IGt { a: u32, b: u32 },
    IGe { a: u32, b: u32 },
    IEq { a: u32, b: u32 },
    INe { a: u32, b: u32 },
    FLt { a: u32, b: u32 },
    FLe { a: u32, b: u32 },
    FGt { a: u32, b: u32 },
    FGe { a: u32, b: u32 },
}

fn compile_function(
    shared: &Shared,
    function: &Function,
    safety: &FunctionSafety,
    carry: Option<Type>,
    for_trace: bool,
) -> Code {
    let slots = function.slot_count();
    let mut c = FunctionCompiler {
        shared,
        safety,
        for_trace,
        locs: vec![Loc { at: 0, n: 0 }; slots],
        types: vec![Type::Float; slots],
        next: 0,
        args: Vec::new(),
        loops: Vec::new(),
        loop_carried_slots: Vec::new(),
        loop_idx_slots: Vec::new(),
        loop_id_to_idx: HashMap::new(),
        carry: None,
        uses: use_counts(function, slots),
        constants: HashMap::new(),
        const_pos: HashMap::new(),
        code: Vec::with_capacity(function.body.len() * 2),
        words_pool: Vec::new(),
        jump_tables: Vec::new(),
        sparse_matches: Vec::new(),
        const_tables: Vec::new(),
        calls: Vec::new(),
        call_args: Vec::new(),
        loop_bounds: Vec::new(),
        misc: Vec::new(),
        has_nop: false,
        pending_mul: None,
        pending_cmp: None,
    };
    if let Some(ty) = carry {
        c.carry = Some(c.alloc(ty));
    }
    c.args = function.args.iter().map(|ty| c.alloc(*ty)).collect();
    c.emit_instructions(&function.body);
    let results = function.results.iter().map(|id| c.loc(id)).collect();
    if c.has_nop {
        c.compact_nops();
    }
    Code {
        frame: c.next,
        args: c.args,
        results,
        code: c.code,
        words_pool: c.words_pool,
        jump_tables: c.jump_tables,
        sparse_matches: c.sparse_matches,
        const_tables: c.const_tables,
        calls: c.calls,
        call_args: c.call_args,
        loop_bounds: c.loop_bounds,
        misc: c.misc,
        locs: c.locs,
    }
}

struct FunctionCompiler<'c> {
    shared: &'c Shared,
    safety: &'c FunctionSafety,
    for_trace: bool,
    locs: Vec<Loc>,
    types: Vec<Type>,
    next: usize,
    args: Vec<Loc>,
    loops: Vec<Loc>,
    loop_carried_slots: Vec<u32>,
    loop_idx_slots: Vec<u32>,
    loop_id_to_idx: HashMap<u32, u32>,
    carry: Option<Loc>,
    uses: Vec<u32>,
    constants: HashMap<u32, Vec<u32>>,
    /// Position in `code` where a single-word `Const1` was emitted.
    const_pos: HashMap<u32, usize>,
    code: Vec<Op>,
    words_pool: Vec<u32>,
    jump_tables: Vec<JumpTable>,
    sparse_matches: Vec<SparseMatch>,
    const_tables: Vec<ConstTable>,
    calls: Vec<CallMeta>,
    call_args: Vec<Loc>,
    loop_bounds: Vec<LoopBoundMeta>,
    misc: Vec<MiscOp>,
    has_nop: bool,
    pending_mul: Option<(u32, usize, PendingMul)>,
    pending_cmp: Option<(u32, usize, PendingCmp)>,
}

/// How many operands name each value, nested blocks included.
fn use_counts(function: &Function, slots: usize) -> Vec<u32> {
    fn walk(instructions: &[Instruction], counts: &mut [u32]) {
        for instruction in instructions {
            let mut note = |id: &ValueId| {
                if let Some(count) = counts.get_mut(id.0 as usize) {
                    *count += 1;
                }
            };
            match &instruction.op {
                IrOp::Unary(_, a) => note(a),
                IrOp::Binary(_, a, b) => {
                    note(a);
                    note(b);
                }
                IrOp::Construct(parts) => parts.iter().for_each(&mut note),
                IrOp::Extract(source, _) => note(source),
                IrOp::Subscript(array, index) => {
                    note(array);
                    note(index);
                }
                IrOp::Call(_, args) | IrOp::Intrinsic(_, args) => args.iter().for_each(&mut note),
                IrOp::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    note(condition);
                    note(&then.result);
                    note(&otherwise.result);
                }
                IrOp::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => {
                    note(scrutinee);
                    for (_, block) in arms {
                        note(&block.result);
                    }
                    note(&otherwise.result);
                }
                IrOp::Loop {
                    bound,
                    init,
                    until,
                    body,
                    ..
                } => {
                    if let Some(bound) = bound {
                        note(bound);
                    }
                    note(init);
                    if let Some(until) = until {
                        note(&until.result);
                    }
                    note(&body.result);
                }
                IrOp::Each { body, .. } | IrOp::Lanes { body } => note(&body.result),
                IrOp::Meet(Some(given)) => note(given),
                IrOp::At(_, a)
                | IrOp::AtLinear(_, a)
                | IrOp::Key(a)
                | IrOp::Typed(a)
                | IrOp::Button(a)
                | IrOp::Stick(a) => note(a),
                IrOp::AtFiltered { at, lod, grad, .. } => {
                    note(at);
                    if let Some(l) = lod {
                        note(l);
                    }
                    if let Some((dx, dy)) = grad {
                        note(dx);
                        note(dy);
                    }
                }
                IrOp::Part { at, path, .. } => {
                    if let Some(at) = at {
                        note(at);
                    }
                    for step in path {
                        if let entelechy_ir::Step::Index(index) = step {
                            note(index);
                        }
                    }
                }
                IrOp::Put(_, a, v) | IrOp::Exchange(a, v) => {
                    note(a);
                    note(v);
                }
                _ => {}
            }
            for block in instruction.op.blocks() {
                walk(&block.body, counts);
            }
        }
    }
    let mut counts = vec![0; slots];
    walk(&function.body, &mut counts);
    let read_outside = function
        .results
        .iter()
        .chain(function.bindings.iter().map(|(id, _)| id));
    for id in read_outside {
        if let Some(count) = counts.get_mut(id.0 as usize) {
            *count += 1;
        }
    }
    counts
}

#[inline]
fn fits_u16(a: usize, b: usize, c: usize, d: usize) -> Option<(u16, u16, u16, u16)> {
    Some((
        u16::try_from(a).ok()?,
        u16::try_from(b).ok()?,
        u16::try_from(c).ok()?,
        u16::try_from(d).ok()?,
    ))
}

impl FunctionCompiler<'_> {
    fn alloc(&mut self, ty: Type) -> Loc {
        let loc = Loc {
            at: self.next,
            n: self.shared.words_of(ty),
        };
        self.next += loc.n;
        loc
    }

    fn alloc_word(&mut self) -> u32 {
        let at = self.next as u32;
        self.next += 1;
        at
    }

    fn define(&mut self, id: ValueId, ty: Type) -> Loc {
        let loc = self.alloc(ty);
        self.locs[id.0 as usize] = loc;
        loc
    }

    fn loc(&self, id: &ValueId) -> Loc {
        self.locs[id.0 as usize]
    }

    fn ty(&self, id: &ValueId) -> Type {
        self.types[id.0 as usize]
    }

    fn stride(&self, id: &ValueId, n: usize) -> usize {
        if self.loc(id).n == 1 && n > 1 { 0 } else { 1 }
    }

    fn lane_stride(&self, id: &ValueId, lanes: usize) -> usize {
        if lanes_of(self.ty(id)) == 1 && lanes > 1 {
            0
        } else {
            1
        }
    }

    fn push(&mut self, op: Op) -> usize {
        let pc = self.code.len();
        self.code.push(op);
        pc
    }

    fn push_misc(&mut self, misc: MiscOp) -> usize {
        let idx = self.misc.len() as u32;
        self.misc.push(misc);
        self.push(Op::Misc { idx })
    }

    fn push_words(&mut self, words: &[u32]) -> u32 {
        let off = self.words_pool.len() as u32;
        self.words_pool.extend_from_slice(words);
        off
    }

    fn emit_copy(&mut self, dst: usize, src: usize, n: usize) {
        if dst == src || n == 0 {
            return;
        }
        match n {
            1 => {
                self.push(Op::Copy1 {
                    dst: dst as u32,
                    src: src as u32,
                });
            }
            2 => {
                self.push(Op::Copy2 {
                    dst: dst as u32,
                    src: src as u32,
                });
            }
            3 => {
                self.push(Op::Copy3 {
                    dst: dst as u32,
                    src: src as u32,
                });
            }
            4 => {
                self.push(Op::Copy4 {
                    dst: dst as u32,
                    src: src as u32,
                });
            }
            _ if n <= u16::MAX as usize => {
                self.push(Op::CopyN {
                    n: n as u16,
                    dst: dst as u32,
                    src: src as u32,
                });
            }
            _ => {
                self.push_misc(MiscOp::Move { dst, src, n });
            }
        }
    }

    fn kill_at(&mut self, pc: usize) {
        self.code[pc] = Op::Nop;
        self.has_nop = true;
    }

    /// Consumes a compile-time 1-word constant if `id` is one, and removes its
    /// `Const1` instruction when nothing else reads it (and not tracing).
    fn const_word(&self, id: &ValueId) -> Option<u32> {
        let words = self.constants.get(&id.0)?;
        (words.len() == 1).then(|| words[0])
    }

    fn retire_const_if_single_use(&mut self, id: &ValueId) {
        if !self.for_trace
            && self.uses[id.0 as usize] == 1
            && let Some(pos) = self.const_pos.remove(&id.0)
        {
            self.kill_at(pos);
        }
    }

    fn emit_instructions(&mut self, instructions: &[Instruction]) {
        self.pending_mul = None;
        self.pending_cmp = None;
        for instruction in instructions {
            let slot = instruction.id.0 as usize;
            self.types[slot] = instruction.ty;
            self.emit_instruction(instruction);
            self.note_constant(instruction);
        }
        self.pending_mul = None;
        self.pending_cmp = None;
    }

    fn emit_instruction(&mut self, instruction: &Instruction) {
        let id = instruction.id;
        let ty = instruction.ty;
        let prev_mul = self.pending_mul.take();
        let prev_cmp = self.pending_cmp.take();

        match &instruction.op {
            IrOp::Const(value) => {
                let dst = self.define(id, ty);
                let words = value.words();
                match words.as_slice() {
                    [w] => {
                        let pc = self.push(Op::Const1 {
                            dst: dst.at as u32,
                            word: *w,
                        });
                        self.const_pos.insert(id.0, pc);
                    }
                    [w0, w1] => {
                        self.push(Op::Const2 {
                            dst: dst.at as u32,
                            w0: *w0,
                            w1: *w1,
                        });
                    }
                    _ if words.len() <= u16::MAX as usize => {
                        let off = self.push_words(&words);
                        self.push(Op::ConstPool {
                            n: words.len() as u16,
                            dst: dst.at as u32,
                            off,
                        });
                    }
                    _ => {
                        let off = self.push_words(&words) as usize;
                        self.push_misc(MiscOp::ConstWords {
                            dst: dst.at,
                            off,
                            n: words.len(),
                        });
                    }
                }
            }
            IrOp::Param(index) => {
                let dst = self.define(id, ty);
                let at = self.shared.param_at[*index as usize];
                if dst.n == 1 {
                    self.push(Op::Param1 {
                        dst: dst.at as u32,
                        at: at as u32,
                    });
                } else if dst.n <= u16::MAX as usize {
                    self.push(Op::ParamN {
                        n: dst.n as u16,
                        dst: dst.at as u32,
                        at: at as u32,
                    });
                } else {
                    self.push_misc(MiscOp::Param {
                        dst: dst.at,
                        at,
                        n: dst.n,
                    });
                }
            }
            IrOp::Arg(index) => {
                self.locs[id.0 as usize] = self.args[*index as usize];
            }
            IrOp::Unary(UnaryOp::Neg, a) => {
                let dst = self.define(id, ty);
                let src = self.loc(a).at;
                let lanes = lanes_of(ty);
                if ty.scalar() == Some(Type::Double) {
                    self.push_misc(MiscOp::DMap1 {
                        f: |v| -v,
                        dst: dst.at,
                        src,
                        n: lanes,
                    });
                } else if ty.scalar() == Some(Type::Long) {
                    self.push_misc(MiscOp::LNeg {
                        dst: dst.at,
                        src,
                        n: lanes,
                    });
                } else if ty == Type::Int {
                    if self.safety.no_overflow_int.contains(&id) {
                        self.push(Op::INeg1Fast {
                            dst: dst.at as u32,
                            src: src as u32,
                        });
                    } else {
                        self.push(Op::INeg1Chk {
                            dst: dst.at as u32,
                            src: src as u32,
                        });
                    }
                } else if ty.int_components().is_some() {
                    self.push_misc(MiscOp::INeg {
                        dst: dst.at,
                        src,
                        n: dst.n,
                        no_overflow: self.safety.no_overflow_int.contains(&id),
                    });
                } else if dst.n == 1 {
                    self.push(Op::FNeg1 {
                        dst: dst.at as u32,
                        src: src as u32,
                    });
                } else if dst.n == 3 {
                    self.push(Op::FNeg3 {
                        dst: dst.at as u32,
                        src: src as u32,
                    });
                } else {
                    self.push_misc(MiscOp::FNeg {
                        dst: dst.at,
                        src,
                        n: dst.n,
                    });
                }
            }
            IrOp::Unary(UnaryOp::Not, a) => {
                let dst = self.define(id, ty);
                self.push(Op::Not1 {
                    dst: dst.at as u32,
                    src: self.loc(a).at as u32,
                });
            }
            IrOp::Binary(op, a, b) => {
                self.emit_binary(id, ty, *op, a, b, prev_mul);
            }
            IrOp::Construct(parts)
                if ty.components().is_none()
                    && parts
                        .iter()
                        .all(|part| self.constants.contains_key(&part.0)) =>
            {
                let dst = self.define(id, ty);
                let words: Vec<u32> = parts
                    .iter()
                    .flat_map(|part| self.constants[&part.0].iter().copied())
                    .collect();
                for part in parts {
                    self.retire_const_if_single_use(part);
                }
                let off = self.push_words(&words);
                if words.len() <= u16::MAX as usize {
                    self.push(Op::ConstPool {
                        n: words.len() as u16,
                        dst: dst.at as u32,
                        off,
                    });
                } else {
                    self.push_misc(MiscOp::ConstWords {
                        dst: dst.at,
                        off: off as usize,
                        n: words.len(),
                    });
                }
            }
            IrOp::Construct(parts) => {
                let dst = self.define(id, ty);
                if ty.components().is_some() && parts.iter().all(|p| self.ty(p) == Type::Float) {
                    match parts.as_slice() {
                        [x, y] => {
                            self.push(Op::Vec2Build {
                                dst: dst.at as u32,
                                x: self.loc(x).at as u32,
                                y: self.loc(y).at as u32,
                            });
                            return;
                        }
                        [x, y, z] => {
                            if let Some((d, lx, ly, lz)) =
                                fits_u16(dst.at, self.loc(x).at, self.loc(y).at, self.loc(z).at)
                            {
                                self.push(Op::Vec3Build {
                                    dst: d,
                                    x: lx,
                                    y: ly,
                                    z: lz,
                                });
                                return;
                            }
                        }
                        [x, y, z, w] => {
                            if let (Ok(d), Ok(lx), Ok(ly), Ok(lz), Ok(lw)) = (
                                u16::try_from(dst.at),
                                u16::try_from(self.loc(x).at),
                                u16::try_from(self.loc(y).at),
                                u16::try_from(self.loc(z).at),
                                u16::try_from(self.loc(w).at),
                            ) {
                                self.push(Op::Vec4Build {
                                    dst: d,
                                    x: lx,
                                    y: ly,
                                    z: lz,
                                    w: lw,
                                });
                                return;
                            }
                        }
                        _ => {}
                    }
                }
                if ty.components().is_none() {
                    self.push_misc(MiscOp::Gather {
                        dst: dst.at,
                        parts: parts.iter().map(|part| self.loc(part)).collect(),
                    });
                } else {
                    self.push_misc(MiscOp::Vector {
                        dst: dst.at,
                        parts: parts
                            .iter()
                            .map(|part| {
                                let widen = match self.ty(part) {
                                    Type::Int | Type::Bool => Widen::Int,
                                    _ => Widen::Float,
                                };
                                (self.loc(part).at, widen)
                            })
                            .collect(),
                    });
                }
            }
            IrOp::Extract(source, component) => {
                let base = self.loc(source);
                let offset = match self.ty(source) {
                    Type::Struct(index) => {
                        self.shared.structs[index as usize].field_offsets[*component as usize]
                    }
                    _ => *component as usize * self.shared.words_of(ty),
                };
                self.locs[id.0 as usize] = Loc {
                    at: base.at + offset,
                    n: self.shared.words_of(ty),
                };
            }
            IrOp::Subscript(array, index) => {
                let base = self.loc(array);
                let index = self.loc(index);
                let count = match self.ty(array) {
                    Type::Struct(struct_index) => self.shared.structs[struct_index as usize]
                        .field_offsets
                        .len(),
                    other => other
                        .order()
                        .or(other.lanes().map(|(n, _)| n))
                        .map_or(1, usize::from),
                };
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Subscript {
                    dst: dst.at,
                    base: base.at,
                    index: index.at,
                    count,
                    n: dst.n,
                });
            }
            IrOp::Call(callee, call_args) => {
                let dst = self.define(id, ty);
                let args_start = self.call_args.len() as u32;
                for arg in call_args {
                    self.call_args.push(self.loc(arg));
                }
                let meta_idx = self.calls.len() as u32;
                self.calls.push(CallMeta {
                    function: *callee,
                    args_start,
                    args_len: call_args.len() as u16,
                    dst: dst.at as u32,
                    n: dst.n as u32,
                    fault_slot: self.loop_carried_slots.last().copied().unwrap_or(u32::MAX),
                });
                self.push(Op::Call { meta: meta_idx });
            }
            IrOp::Intrinsic(intrinsic, call_args) => {
                let dst = self.define(id, ty);
                self.emit_intrinsic(*intrinsic, call_args, dst, ty);
            }
            IrOp::If {
                condition,
                then,
                otherwise,
            } => {
                let dst = self.define(id, ty);
                let cond_slot = self.loc(condition).at as u32;
                // Branchless `Select1` for pure value-selecting 1-word `if` with empty bodies.
                if !self.for_trace
                    && dst.n == 1
                    && then.body.is_empty()
                    && otherwise.body.is_empty()
                    && let Some((d, c, a, b)) = fits_u16(
                        dst.at,
                        cond_slot as usize,
                        self.loc(&then.result).at,
                        self.loc(&otherwise.result).at,
                    )
                {
                    self.push(Op::Select1 {
                        dst: d,
                        cond: c,
                        a,
                        b,
                    });
                    return;
                }
                // Fuse adjacent single-use comparison into compare-and-branch when not tracing.
                let branch_pc = if !self.for_trace
                    && self.uses[condition.0 as usize] == 1
                    && let Some((cid, cpos, cmp)) = prev_cmp
                    && cid == condition.0
                {
                    self.kill_at(cpos);
                    let op = match cmp {
                        PendingCmp::IEqImm { a, imm } => Op::JmpIfIEqImmFalse { a, imm, target: 0 },
                        PendingCmp::INeImm { a, imm } => Op::JmpIfINeImmFalse { a, imm, target: 0 },
                        PendingCmp::ILtImm { a, imm } => Op::JmpIfILtImmFalse { a, imm, target: 0 },
                        PendingCmp::IGeImm { a, imm } => Op::JmpIfIGeImmFalse { a, imm, target: 0 },
                        PendingCmp::ILt { a, b } => Op::JmpIfILtFalse { a, b, target: 0 },
                        PendingCmp::ILe { a, b } => Op::JmpIfILeFalse { a, b, target: 0 },
                        PendingCmp::IGt { a, b } => Op::JmpIfIGtFalse { a, b, target: 0 },
                        PendingCmp::IGe { a, b } => Op::JmpIfIGeFalse { a, b, target: 0 },
                        PendingCmp::IEq { a, b } => Op::JmpIfIEqFalse { a, b, target: 0 },
                        PendingCmp::INe { a, b } => Op::JmpIfINeFalse { a, b, target: 0 },
                        PendingCmp::FLt { a, b } => Op::JmpIfFLtFalse { a, b, target: 0 },
                        PendingCmp::FLe { a, b } => Op::JmpIfFLeFalse { a, b, target: 0 },
                        PendingCmp::FGt { a, b } => Op::JmpIfFGtFalse { a, b, target: 0 },
                        PendingCmp::FGe { a, b } => Op::JmpIfFGeFalse { a, b, target: 0 },
                    };
                    self.push(op)
                } else {
                    self.push(Op::JumpIfFalse {
                        cond: cond_slot,
                        target: 0,
                    })
                };

                self.emit_instructions(&then.body);
                let then_res = self.loc(&then.result).at;
                self.emit_copy(dst.at, then_res, dst.n);
                let end_jump_pc = self.push(Op::Jump { target: 0 });

                let else_pc = self.code.len() as u32;
                patch_target(&mut self.code[branch_pc], else_pc);

                self.emit_instructions(&otherwise.body);
                let else_res = self.loc(&otherwise.result).at;
                self.emit_copy(dst.at, else_res, dst.n);

                let end_pc = self.code.len() as u32;
                patch_target(&mut self.code[end_jump_pc], end_pc);
            }
            IrOp::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                self.emit_match(id, ty, scrutinee, arms, otherwise);
            }
            IrOp::Loop {
                count,
                bound,
                init,
                until,
                body,
            } => {
                let dst = self.define(id, ty);
                let init_at = self.loc(init).at;
                self.emit_copy(dst.at, init_at, dst.n);

                let idx_slot = self.alloc_word();
                let limit_slot = self.alloc_word();
                self.loop_id_to_idx.insert(id.0, idx_slot);

                let header_pc = match bound {
                    None => {
                        if let (Ok(i), Ok(l)) = (u16::try_from(idx_slot), u16::try_from(limit_slot))
                        {
                            self.push(Op::LoopInitConst {
                                idx: i,
                                limit: l,
                                count: *count,
                                end: 0,
                            })
                        } else {
                            self.push_misc(MiscOp::LoopInitConstLarge {
                                idx: idx_slot as usize,
                                limit: limit_slot as usize,
                                count: *count,
                                end: 0,
                            })
                        }
                    }
                    Some(b) => {
                        let bound_at = self.loc(b).at;
                        if let (Ok(i), Ok(l)) = (u16::try_from(idx_slot), u16::try_from(limit_slot))
                        {
                            let meta = self.loop_bounds.len() as u32;
                            self.loop_bounds.push(LoopBoundMeta {
                                max_count: *count,
                                end_pc: 0,
                            });
                            self.push(Op::LoopInitBound {
                                idx: i,
                                limit: l,
                                bound: bound_at as u32,
                                meta,
                            })
                        } else {
                            self.push_misc(MiscOp::LoopInitBoundLarge {
                                idx: idx_slot as usize,
                                limit: limit_slot as usize,
                                bound: bound_at,
                                max_count: *count,
                                end: 0,
                            })
                        }
                    }
                };

                let body_pc = self.code.len() as u32;
                self.loops.push(dst);
                self.loop_carried_slots.push(dst.at as u32);
                self.loop_idx_slots.push(idx_slot);

                let until_jump_pc = if let Some(until) = until {
                    self.emit_instructions(&until.body);
                    let done = self.loc(&until.result).at as u32;
                    Some(self.push(Op::JumpIfTrue {
                        cond: done,
                        target: 0,
                    }))
                } else {
                    None
                };

                self.emit_instructions(&body.body);
                let body_res = self.loc(&body.result).at;
                self.emit_copy(dst.at, body_res, dst.n);

                self.loop_idx_slots.pop();
                self.loop_carried_slots.pop();
                self.loops.pop();

                self.push(Op::LoopNext {
                    idx: idx_slot,
                    limit: limit_slot,
                    body: body_pc,
                });

                let end_pc = self.code.len() as u32;
                self.patch_loop_end(header_pc, end_pc);
                if let Some(uj) = until_jump_pc {
                    patch_target(&mut self.code[uj], end_pc);
                }
            }
            IrOp::Each { count, body } => {
                let dst = self.define(id, ty);
                let elem_n = dst.n / (*count as usize).max(1);
                let idx_slot = self.alloc_word();
                let limit_slot = self.alloc_word();
                let header_pc =
                    if let (Ok(i), Ok(l)) = (u16::try_from(idx_slot), u16::try_from(limit_slot)) {
                        self.push(Op::LoopInitConst {
                            idx: i,
                            limit: l,
                            count: *count,
                            end: 0,
                        })
                    } else {
                        self.push_misc(MiscOp::LoopInitConstLarge {
                            idx: idx_slot as usize,
                            limit: limit_slot as usize,
                            count: *count,
                            end: 0,
                        })
                    };

                let body_pc = self.code.len() as u32;
                self.loop_idx_slots.push(idx_slot);
                self.emit_instructions(&body.body);
                let body_res = self.loc(&body.result).at;
                self.loop_idx_slots.pop();

                if let (Ok(d), Ok(n)) = (u16::try_from(dst.at), u16::try_from(elem_n)) {
                    self.push(Op::EachCopy {
                        dst: d,
                        n,
                        src: body_res as u32,
                        idx: idx_slot,
                    });
                } else {
                    self.push_misc(MiscOp::EachCopyLarge {
                        dst: dst.at,
                        n: elem_n,
                        src: body_res,
                        idx: idx_slot as usize,
                    });
                }
                self.push(Op::LoopNext {
                    idx: idx_slot,
                    limit: limit_slot,
                    body: body_pc,
                });
                let end_pc = self.code.len() as u32;
                self.patch_loop_end(header_pc, end_pc);
            }
            IrOp::Lanes { body } => {
                let dst = self.define(id, ty);
                let lanes = match self.shared.records[match ty {
                    Type::Struct(index) => index as usize,
                    _ => unreachable!("lanes give an array"),
                }]
                .fields
                .len()
                {
                    0 => 1,
                    lanes => lanes,
                };
                let misc_idx = self.misc.len();
                self.misc.push(MiscOp::Lanes(LanesMeta {
                    start: 0,
                    end: 0,
                    dst: dst.at,
                    result: 0,
                    n: dst.n / lanes,
                }));
                self.push(Op::Misc {
                    idx: misc_idx as u32,
                });
                let start = self.code.len() as u32;
                self.emit_instructions(&body.body);
                let result = self.loc(&body.result).at;
                let end = self.code.len() as u32;
                if let MiscOp::Lanes(meta) = &mut self.misc[misc_idx] {
                    meta.start = start;
                    meta.end = end;
                    meta.result = result;
                }
            }
            IrOp::Meet(given) => {
                let dst = self.define(id, ty);
                let given = given.map(|g| {
                    let loc = self.loc(&g);
                    (loc.at, loc.n)
                });
                self.push_misc(MiscOp::Meet { dst: dst.at, given });
            }
            IrOp::Carried => {
                self.locs[id.0 as usize] = self
                    .loops
                    .last()
                    .copied()
                    .or(self.carry)
                    .expect("validation guarantees a loop or a scan");
            }
            IrOp::Index => {
                let dst = self.define(id, ty);
                if let Some(&idx_slot) = self.loop_idx_slots.last() {
                    self.push(Op::Copy1 {
                        dst: dst.at as u32,
                        src: idx_slot,
                    });
                } else {
                    self.push(Op::ScanIndex { dst: dst.at as u32 });
                }
            }
            IrOp::Coord => {
                let dst = self.define(id, ty);
                match dst.n {
                    2 => {
                        self.push(Op::Coord2 { dst: dst.at as u32 });
                    }
                    3 => {
                        self.push(Op::Coord3 { dst: dst.at as u32 });
                    }
                    _ => {
                        self.push_misc(MiscOp::Coord {
                            dst: dst.at,
                            n: dst.n,
                        });
                    }
                }
            }
            IrOp::Domain => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Extent { dst: dst.at });
            }
            IrOp::Element => {
                let dst = self.define(id, ty);
                self.push(Op::Element { dst: dst.at as u32 });
            }
            IrOp::Lane => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Lane { dst: dst.at });
            }
            IrOp::Exchange(value, lane) => {
                let n = self.loc(value).n;
                let lane = self.loc(lane).at;
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Exchange {
                    dst: dst.at,
                    lane,
                    n,
                });
            }
            IrOp::Time => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Time { dst: dst.at });
            }
            IrOp::Clock => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Clock { dst: dst.at });
            }
            IrOp::Rate => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Rate { dst: dst.at });
            }
            IrOp::Queued => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Queued { dst: dst.at });
            }
            IrOp::Pointer => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Pointer { dst: dst.at });
            }
            IrOp::PointerDown => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::PointerDown { dst: dst.at });
            }
            IrOp::Key(code) => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Key {
                    dst: dst.at,
                    code: self.loc(code).at,
                });
            }
            IrOp::Typed(k) => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Typed {
                    dst: dst.at,
                    k: self.loc(k).at,
                });
            }
            IrOp::Button(code) => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Button {
                    dst: dst.at,
                    code: self.loc(code).at,
                });
            }
            IrOp::Stick(which) => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Stick {
                    dst: dst.at,
                    which: self.loc(which).at,
                });
            }
            IrOp::Wheel => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Wheel { dst: dst.at });
            }
            IrOp::Pads => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Pads { dst: dst.at });
            }
            IrOp::Window => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Window { dst: dst.at });
            }
            IrOp::Scale => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Scale { dst: dst.at });
            }
            IrOp::Count(input) => {
                let dst = self.define(id, ty);
                self.push(Op::Count {
                    input: *input as u16,
                    dst: dst.at as u32,
                });
            }
            IrOp::Size(input) => {
                let dst = self.define(id, ty);
                let inp = *input as usize;
                if self.shared.input_shapes[inp] == Shape::Grid && inp <= u16::MAX as usize {
                    self.push(Op::Size2 {
                        input: inp as u16,
                        dst: dst.at as u32,
                    });
                } else {
                    self.push_misc(MiscOp::Size {
                        dst: dst.at,
                        input: inp,
                    });
                }
            }
            IrOp::Sample(input) => {
                let dst = self.define(id, ty);
                let inp = *input as usize;
                if !self.shared.memories[inp] && inp <= u16::MAX as usize {
                    if dst.n == 1 {
                        self.push(Op::Sample1 {
                            input: inp as u16,
                            dst: dst.at as u32,
                        });
                        return;
                    }
                    if dst.n == 4 {
                        self.push(Op::Sample4 {
                            input: inp as u16,
                            dst: dst.at as u32,
                        });
                        return;
                    }
                }
                self.push_misc(MiscOp::Sample {
                    dst: dst.at,
                    input: inp,
                    n: dst.n,
                });
            }
            IrOp::At(input, index) => {
                let dst = self.define(id, ty);
                let inp = *input as usize;
                let addr = self.loc(index).at;
                let kind = self.address(index);
                if matches!(kind, Address::Int)
                    && self.shared.input_shapes[inp] == Shape::Rows
                    && self.shared.input_words[inp] == 1
                    && dst.n == 1
                    && inp <= u16::MAX as usize
                {
                    let in_bounds = self.safety.in_bounds_rows_at.contains(&id);
                    let op = match (self.shared.memories[inp], in_bounds) {
                        (true, true) => Op::AtMemRows1InBounds {
                            input: inp as u16,
                            dst: dst.at as u32,
                            addr: addr as u32,
                        },
                        (true, false) => Op::AtMemRows1 {
                            input: inp as u16,
                            dst: dst.at as u32,
                            addr: addr as u32,
                        },
                        (false, true) => Op::AtRows1InBounds {
                            input: inp as u16,
                            dst: dst.at as u32,
                            addr: addr as u32,
                        },
                        (false, false) => Op::AtRows1 {
                            input: inp as u16,
                            dst: dst.at as u32,
                            addr: addr as u32,
                        },
                    };
                    self.push(op);
                } else if !self.shared.memories[inp]
                    && self.shared.input_shapes[inp] == Shape::Grid
                    && matches!(kind, Address::Vec2)
                    && inp <= u16::MAX as usize
                    && matches!(dst.n, 1 | 2 | 4)
                {
                    let op = match dst.n {
                        1 => Op::AtGrid1 {
                            input: inp as u16,
                            dst: dst.at as u32,
                            addr: addr as u32,
                        },
                        2 => Op::AtGrid2 {
                            input: inp as u16,
                            dst: dst.at as u32,
                            addr: addr as u32,
                        },
                        _ => Op::AtGrid4 {
                            input: inp as u16,
                            dst: dst.at as u32,
                            addr: addr as u32,
                        },
                    };
                    self.push(op);
                } else {
                    self.push_misc(MiscOp::At {
                        dst: dst.at,
                        input: inp,
                        address: addr,
                        kind,
                        n: dst.n,
                    });
                }
            }
            IrOp::Part { input, at, path } => {
                let dst = self.define(id, ty);
                let inp = *input as usize;
                let element = self.shared.elements[inp];
                let layout = entelechy_ir::part_layout(&self.shared.records, element, path)
                    .expect("a path validation walked");
                let base = layout.base;
                if !self.shared.memories[inp]
                    && self.shared.input_shapes[inp] == Shape::Rows
                    && dst.n == 1
                    && layout.steps.is_empty()
                    && inp <= u16::MAX as usize
                    && base <= u16::MAX as usize
                    && let Some(at_id) = at
                    && matches!(self.address(at_id), Address::Int)
                {
                    self.push(Op::PartRowsOffset1 {
                        input: inp as u16,
                        offset: base as u16,
                        dst: dst.at as u32,
                        addr: self.loc(at_id).at as u32,
                    });
                } else {
                    let steps = layout
                        .steps
                        .iter()
                        .map(|(index, count, stride)| (self.loc(index).at, *count, *stride))
                        .collect();
                    self.push_misc(MiscOp::Part(PartMeta {
                        dst: dst.at,
                        input: inp,
                        address: at.map(|at| (self.loc(&at).at, self.address(&at))),
                        base,
                        steps,
                        n: dst.n,
                    }));
                }
            }
            IrOp::AtLinear(input, position) => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::AtLinear {
                    dst: dst.at,
                    input: *input as usize,
                    position: self.loc(position).at,
                    kind: self.address(position),
                    n: dst.n,
                });
            }
            IrOp::AtFiltered {
                input,
                at,
                repeat,
                lod,
                grad,
            } => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::AtFiltered {
                    dst: dst.at,
                    input: *input as usize,
                    position: self.loc(at).at,
                    kind: self.address(at),
                    repeat: *repeat,
                    lod: lod.as_ref().map(|l| self.loc(l).at),
                    grad: grad
                        .as_ref()
                        .map(|(dx, dy)| (self.loc(dx).at, self.loc(dy).at)),
                    n: dst.n,
                });
            }
            IrOp::Put(input, address, value) => {
                let dst = self.define(id, ty);
                let inp = *input as usize;
                let addr = self.loc(address).at;
                let val = self.loc(value).at;
                let kind = self.address(address);
                if self.shared.memories[inp]
                    && self.shared.input_shapes[inp] == Shape::Rows
                    && self.shared.input_words[inp] == 1
                    && matches!(kind, Address::Int)
                    && dst.n == 1
                    && inp <= u16::MAX as usize
                    && let Ok(d) = u16::try_from(dst.at)
                {
                    self.push(Op::PutMemRows1 {
                        input: inp as u16,
                        dst: d,
                        addr: addr as u32,
                        val: val as u32,
                    });
                } else {
                    self.push_misc(MiscOp::Put {
                        dst: dst.at,
                        input: inp,
                        address: addr,
                        kind,
                        value: val,
                        n: dst.n,
                    });
                }
            }
            IrOp::Emit(pair) => {
                let dst = self.define(id, ty);
                self.push_misc(MiscOp::Emit {
                    dst: dst.at,
                    pair: self.loc(pair).at,
                    n: dst.n,
                });
            }
            IrOp::Spend(loop_id) => {
                let dst = self.define(id, ty);
                let ran = *self
                    .loop_id_to_idx
                    .get(&loop_id.0)
                    .expect("spend names a compiled loop in this function");
                self.push(Op::SpendSlot {
                    dst: dst.at as u32,
                    ran,
                });
            }
            IrOp::Look => {
                let dst = self.define(id, ty);
                let fault_slot = self.loop_carried_slots.last().copied().unwrap_or(u32::MAX);
                self.push(Op::LookBudget {
                    dst: dst.at as u32,
                    fault_slot,
                });
            }
        }
    }

    fn emit_binary(
        &mut self,
        id: ValueId,
        ty: Type,
        op: BinaryOp,
        a: &ValueId,
        b: &ValueId,
        prev_mul: Option<(u32, usize, PendingMul)>,
    ) {
        let dst = self.define(id, ty);
        let (ta, tb) = (self.ty(a), self.ty(b));
        let (la, lb) = (self.loc(a), self.loc(b));
        if ta.is_64bit() {
            let misc = self.binary64(op, a, b, ty, dst);
            self.push_misc(misc);
            return;
        }
        let no_ovf = self.safety.no_overflow_int.contains(&id);
        let safe_div = self.safety.safe_div_rem.contains(&id);

        match op {
            BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
            | BinaryOp::Shr
            | BinaryOp::Ushr => {
                if dst.n == 1 {
                    let commutative =
                        matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor);
                    if let Some(imm) = self.const_word(b) {
                        self.retire_const_if_single_use(b);
                        let inst = match op {
                            BinaryOp::BitAnd => Op::IBitAndImm {
                                dst: dst.at as u32,
                                a: la.at as u32,
                                imm,
                            },
                            BinaryOp::BitOr => Op::IBitOrImm {
                                dst: dst.at as u32,
                                a: la.at as u32,
                                imm,
                            },
                            BinaryOp::BitXor => Op::IBitXorImm {
                                dst: dst.at as u32,
                                a: la.at as u32,
                                imm,
                            },
                            BinaryOp::Shl => Op::IShlImm {
                                dst: dst.at as u32,
                                a: la.at as u32,
                                imm,
                            },
                            BinaryOp::Shr => Op::IShrImm {
                                dst: dst.at as u32,
                                a: la.at as u32,
                                imm,
                            },
                            BinaryOp::Ushr => Op::IUshrImm {
                                dst: dst.at as u32,
                                a: la.at as u32,
                                imm,
                            },
                            _ => unreachable!(),
                        };
                        self.push(inst);
                        return;
                    }
                    if commutative && let Some(imm) = self.const_word(a) {
                        self.retire_const_if_single_use(a);
                        let inst = match op {
                            BinaryOp::BitAnd => Op::IBitAndImm {
                                dst: dst.at as u32,
                                a: lb.at as u32,
                                imm,
                            },
                            BinaryOp::BitOr => Op::IBitOrImm {
                                dst: dst.at as u32,
                                a: lb.at as u32,
                                imm,
                            },
                            BinaryOp::BitXor => Op::IBitXorImm {
                                dst: dst.at as u32,
                                a: lb.at as u32,
                                imm,
                            },
                            _ => unreachable!(),
                        };
                        self.push(inst);
                        return;
                    }
                    let inst = match op {
                        BinaryOp::BitAnd => Op::IBitAnd1 {
                            dst: dst.at as u32,
                            a: la.at as u32,
                            b: lb.at as u32,
                        },
                        BinaryOp::BitOr => Op::IBitOr1 {
                            dst: dst.at as u32,
                            a: la.at as u32,
                            b: lb.at as u32,
                        },
                        BinaryOp::BitXor => Op::IBitXor1 {
                            dst: dst.at as u32,
                            a: la.at as u32,
                            b: lb.at as u32,
                        },
                        BinaryOp::Shl => Op::IShl1 {
                            dst: dst.at as u32,
                            a: la.at as u32,
                            b: lb.at as u32,
                        },
                        BinaryOp::Shr => Op::IShr1 {
                            dst: dst.at as u32,
                            a: la.at as u32,
                            b: lb.at as u32,
                        },
                        BinaryOp::Ushr => Op::IUshr1 {
                            dst: dst.at as u32,
                            a: la.at as u32,
                            b: lb.at as u32,
                        },
                        _ => unreachable!(),
                    };
                    self.push(inst);
                } else {
                    self.push_misc(MiscOp::IBin {
                        op,
                        dst: dst.at,
                        a: la.at,
                        sa: self.stride(a, dst.n),
                        b: lb.at,
                        sb: self.stride(b, dst.n),
                        n: dst.n,
                        no_overflow: no_ovf,
                        safe_div_rem: safe_div,
                    });
                }
            }
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem => {
                if ta == Type::Int || ty.int_components().is_some() {
                    if dst.n == 1 {
                        // Immediate folds for Int Add / Sub / Mul.
                        if op == BinaryOp::Add {
                            if let Some(w) = self.const_word(b) {
                                self.retire_const_if_single_use(b);
                                let imm = w as i32;
                                self.push(if no_ovf {
                                    Op::IAddImmFast {
                                        dst: dst.at as u32,
                                        a: la.at as u32,
                                        imm,
                                    }
                                } else {
                                    Op::IAddImmChk {
                                        dst: dst.at as u32,
                                        a: la.at as u32,
                                        imm,
                                    }
                                });
                                return;
                            }
                            if let Some(w) = self.const_word(a) {
                                self.retire_const_if_single_use(a);
                                let imm = w as i32;
                                self.push(if no_ovf {
                                    Op::IAddImmFast {
                                        dst: dst.at as u32,
                                        a: lb.at as u32,
                                        imm,
                                    }
                                } else {
                                    Op::IAddImmChk {
                                        dst: dst.at as u32,
                                        a: lb.at as u32,
                                        imm,
                                    }
                                });
                                return;
                            }
                        } else if op == BinaryOp::Sub
                            && let Some(w) = self.const_word(b)
                            && (w as i32) != i32::MIN
                        {
                            self.retire_const_if_single_use(b);
                            let imm = -(w as i32);
                            self.push(if no_ovf {
                                Op::IAddImmFast {
                                    dst: dst.at as u32,
                                    a: la.at as u32,
                                    imm,
                                }
                            } else {
                                Op::IAddImmChk {
                                    dst: dst.at as u32,
                                    a: la.at as u32,
                                    imm,
                                }
                            });
                            return;
                        } else if op == BinaryOp::Mul && no_ovf {
                            if let Some(w) = self.const_word(b) {
                                self.retire_const_if_single_use(b);
                                self.push(Op::IMulImmFast {
                                    dst: dst.at as u32,
                                    a: la.at as u32,
                                    imm: w as i32,
                                });
                                return;
                            }
                            if let Some(w) = self.const_word(a) {
                                self.retire_const_if_single_use(a);
                                self.push(Op::IMulImmFast {
                                    dst: dst.at as u32,
                                    a: lb.at as u32,
                                    imm: w as i32,
                                });
                                return;
                            }
                        }
                        let (da, aa, bb) = (dst.at as u32, la.at as u32, lb.at as u32);
                        let inst = match (op, no_ovf, safe_div) {
                            (BinaryOp::Add, true, _) => Op::IAdd1Fast {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            (BinaryOp::Add, false, _) => Op::IAdd1Chk {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            (BinaryOp::Sub, true, _) => Op::ISub1Fast {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            (BinaryOp::Sub, false, _) => Op::ISub1Chk {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            (BinaryOp::Mul, true, _) => Op::IMul1Fast {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            (BinaryOp::Mul, false, _) => Op::IMul1Chk {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            (BinaryOp::Div, _, true) => Op::IDiv1Fast {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            (BinaryOp::Div, _, false) => Op::IDiv1Chk {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            (BinaryOp::Rem, _, true) => Op::IRem1Fast {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            (BinaryOp::Rem, _, false) => Op::IRem1Chk {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            _ => unreachable!(),
                        };
                        self.push(inst);
                    } else {
                        self.push_misc(MiscOp::IBin {
                            op,
                            dst: dst.at,
                            a: la.at,
                            sa: self.stride(a, dst.n),
                            b: lb.at,
                            sb: self.stride(b, dst.n),
                            n: dst.n,
                            no_overflow: no_ovf,
                            safe_div_rem: safe_div,
                        });
                    }
                } else {
                    self.emit_float_binary(id, op, a, b, dst, prev_mul);
                }
            }
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
                if ta == Type::Int {
                    if let Some(w) = self.const_word(b) {
                        let imm = w as i32;
                        let folded = match op {
                            BinaryOp::Less => Some((
                                Op::ICmpLtImm1 {
                                    dst: dst.at as u32,
                                    a: la.at as u32,
                                    imm,
                                },
                                PendingCmp::ILtImm {
                                    a: la.at as u32,
                                    imm,
                                },
                            )),
                            BinaryOp::GreaterEqual => Some((
                                Op::ICmpGeImm1 {
                                    dst: dst.at as u32,
                                    a: la.at as u32,
                                    imm,
                                },
                                PendingCmp::IGeImm {
                                    a: la.at as u32,
                                    imm,
                                },
                            )),
                            BinaryOp::LessEqual if imm < i32::MAX => Some((
                                Op::ICmpLtImm1 {
                                    dst: dst.at as u32,
                                    a: la.at as u32,
                                    imm: imm + 1,
                                },
                                PendingCmp::ILtImm {
                                    a: la.at as u32,
                                    imm: imm + 1,
                                },
                            )),
                            BinaryOp::Greater if imm < i32::MAX => Some((
                                Op::ICmpGeImm1 {
                                    dst: dst.at as u32,
                                    a: la.at as u32,
                                    imm: imm + 1,
                                },
                                PendingCmp::IGeImm {
                                    a: la.at as u32,
                                    imm: imm + 1,
                                },
                            )),
                            _ => None,
                        };
                        if let Some((inst, cmp)) = folded {
                            self.retire_const_if_single_use(b);
                            let pc = self.push(inst);
                            self.pending_cmp = Some((id.0, pc, cmp));
                            return;
                        }
                    }
                    let (da, aa, bb) = (dst.at as u32, la.at as u32, lb.at as u32);
                    let (inst, cmp) = match op {
                        BinaryOp::Less => (
                            Op::ICmpLt1 {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            PendingCmp::ILt { a: aa, b: bb },
                        ),
                        BinaryOp::LessEqual => (
                            Op::ICmpLe1 {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            PendingCmp::ILe { a: aa, b: bb },
                        ),
                        BinaryOp::Greater => (
                            Op::ICmpGt1 {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            PendingCmp::IGt { a: aa, b: bb },
                        ),
                        _ => (
                            Op::ICmpGe1 {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            PendingCmp::IGe { a: aa, b: bb },
                        ),
                    };
                    let pc = self.push(inst);
                    self.pending_cmp = Some((id.0, pc, cmp));
                } else {
                    let (da, aa, bb) = (dst.at as u32, la.at as u32, lb.at as u32);
                    let (inst, cmp) = match op {
                        BinaryOp::Less => (
                            Op::FCmpLt1 {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            PendingCmp::FLt { a: aa, b: bb },
                        ),
                        BinaryOp::LessEqual => (
                            Op::FCmpLe1 {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            PendingCmp::FLe { a: aa, b: bb },
                        ),
                        BinaryOp::Greater => (
                            Op::FCmpGt1 {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            PendingCmp::FGt { a: aa, b: bb },
                        ),
                        _ => (
                            Op::FCmpGe1 {
                                dst: da,
                                a: aa,
                                b: bb,
                            },
                            PendingCmp::FGe { a: aa, b: bb },
                        ),
                    };
                    let pc = self.push(inst);
                    self.pending_cmp = Some((id.0, pc, cmp));
                }
            }
            BinaryOp::Equal | BinaryOp::NotEqual => {
                let negate = op == BinaryOp::NotEqual;
                if (matches!(ta, Type::Int | Type::Bool) || ta.int_components().is_some())
                    && tb == ta
                {
                    if la.n == 1 {
                        if let Some(w) = self.const_word(b) {
                            self.retire_const_if_single_use(b);
                            let imm = w as i32;
                            let pc = self.push(if negate {
                                Op::INeImm1 {
                                    dst: dst.at as u32,
                                    a: la.at as u32,
                                    imm,
                                }
                            } else {
                                Op::IEqImm1 {
                                    dst: dst.at as u32,
                                    a: la.at as u32,
                                    imm,
                                }
                            });
                            self.pending_cmp = Some((
                                id.0,
                                pc,
                                if negate {
                                    PendingCmp::INeImm {
                                        a: la.at as u32,
                                        imm,
                                    }
                                } else {
                                    PendingCmp::IEqImm {
                                        a: la.at as u32,
                                        imm,
                                    }
                                },
                            ));
                            return;
                        }
                        if let Some(w) = self.const_word(a) {
                            self.retire_const_if_single_use(a);
                            let imm = w as i32;
                            let pc = self.push(if negate {
                                Op::INeImm1 {
                                    dst: dst.at as u32,
                                    a: lb.at as u32,
                                    imm,
                                }
                            } else {
                                Op::IEqImm1 {
                                    dst: dst.at as u32,
                                    a: lb.at as u32,
                                    imm,
                                }
                            });
                            self.pending_cmp = Some((
                                id.0,
                                pc,
                                if negate {
                                    PendingCmp::INeImm {
                                        a: lb.at as u32,
                                        imm,
                                    }
                                } else {
                                    PendingCmp::IEqImm {
                                        a: lb.at as u32,
                                        imm,
                                    }
                                },
                            ));
                            return;
                        }
                        let (da, aa, bb) = (dst.at as u32, la.at as u32, lb.at as u32);
                        let pc = self.push(if negate {
                            Op::INe1 {
                                dst: da,
                                a: aa,
                                b: bb,
                            }
                        } else {
                            Op::IEq1 {
                                dst: da,
                                a: aa,
                                b: bb,
                            }
                        });
                        self.pending_cmp = Some((
                            id.0,
                            pc,
                            if negate {
                                PendingCmp::INe { a: aa, b: bb }
                            } else {
                                PendingCmp::IEq { a: aa, b: bb }
                            },
                        ));
                    } else {
                        self.push_misc(MiscOp::IEq {
                            dst: dst.at,
                            a: la.at,
                            b: lb.at,
                            n: la.n,
                            negate,
                        });
                    }
                } else if la.n == 1 {
                    let (da, aa, bb) = (dst.at as u32, la.at as u32, lb.at as u32);
                    self.push(if negate {
                        Op::FNe1 {
                            dst: da,
                            a: aa,
                            b: bb,
                        }
                    } else {
                        Op::FEq1 {
                            dst: da,
                            a: aa,
                            b: bb,
                        }
                    });
                } else {
                    self.push_misc(MiscOp::FEq {
                        dst: dst.at,
                        a: la.at,
                        b: lb.at,
                        n: la.n,
                        negate,
                    });
                }
            }
            BinaryOp::And => {
                self.push(Op::And1 {
                    dst: dst.at as u32,
                    a: la.at as u32,
                    b: lb.at as u32,
                });
            }
            BinaryOp::Or => {
                self.push(Op::Or1 {
                    dst: dst.at as u32,
                    a: la.at as u32,
                    b: lb.at as u32,
                });
            }
        }
    }

    fn emit_float_binary(
        &mut self,
        id: ValueId,
        op: BinaryOp,
        a: &ValueId,
        b: &ValueId,
        dst: Loc,
        prev_mul: Option<(u32, usize, PendingMul)>,
    ) {
        let (la, lb) = (self.loc(a), self.loc(b));
        let (sa, sb) = (self.stride(a, dst.n), self.stride(b, dst.n));

        // IEEE-exact mul-add / mul-sub fusion on adjacent single-use Mul when not tracing.
        if !self.for_trace
            && matches!(op, BinaryOp::Add | BinaryOp::Sub)
            && let Some((mid, mpos, kind)) = prev_mul
            && self.uses[mid as usize] == 1
        {
            let mul_is_a = mid == a.0;
            let mul_is_b = mid == b.0;
            if mul_is_a || mul_is_b {
                let other = if mul_is_a { lb.at } else { la.at };
                let other_stride = if mul_is_a { sb } else { sa };
                match (kind, op, mul_is_a, other_stride) {
                    (PendingMul::Scalar { a: ma, b: mb }, BinaryOp::Add, _, _) => {
                        if let Some((d, x, y, z)) =
                            fits_u16(dst.at, ma as usize, mb as usize, other)
                        {
                            self.kill_at(mpos);
                            self.push(Op::FMulAdd1 {
                                dst: d,
                                a: x,
                                b: y,
                                c: z,
                            });
                            return;
                        }
                    }
                    (PendingMul::Scalar { a: ma, b: mb }, BinaryOp::Sub, true, _) => {
                        if let Some((d, x, y, z)) =
                            fits_u16(dst.at, ma as usize, mb as usize, other)
                        {
                            self.kill_at(mpos);
                            self.push(Op::FMulSub1 {
                                dst: d,
                                a: x,
                                b: y,
                                c: z,
                            });
                            return;
                        }
                    }
                    (PendingMul::Scalar { a: ma, b: mb }, BinaryOp::Sub, false, _) => {
                        if let Some((d, x, y, z)) =
                            fits_u16(dst.at, ma as usize, mb as usize, other)
                        {
                            self.kill_at(mpos);
                            self.push(Op::FSubMul1 {
                                dst: d,
                                a: x,
                                b: y,
                                c: z,
                            });
                            return;
                        }
                    }
                    (PendingMul::Vec3 { a: ma, b: mb }, BinaryOp::Add, _, 1) => {
                        if let Some((d, x, y, z)) =
                            fits_u16(dst.at, ma as usize, mb as usize, other)
                        {
                            self.kill_at(mpos);
                            self.push(Op::FMulAdd3 {
                                dst: d,
                                a: x,
                                b: y,
                                c: z,
                            });
                            return;
                        }
                    }
                    (PendingMul::Vec3Scalar { v, s }, BinaryOp::Add, _, 1) => {
                        if let Some((d, x, y, z)) = fits_u16(dst.at, v as usize, s as usize, other)
                        {
                            self.kill_at(mpos);
                            self.push(Op::FMulAddS3 {
                                dst: d,
                                v: x,
                                s: y,
                                c: z,
                            });
                            return;
                        }
                    }
                    (PendingMul::Vec4 { a: ma, b: mb }, BinaryOp::Add, _, 1) => {
                        if let Some((d, x, y, z)) =
                            fits_u16(dst.at, ma as usize, mb as usize, other)
                        {
                            self.kill_at(mpos);
                            self.push(Op::FMulAdd4 {
                                dst: d,
                                a: x,
                                b: y,
                                c: z,
                            });
                            return;
                        }
                    }
                    (PendingMul::Vec4Scalar { v, s }, BinaryOp::Add, _, 1) => {
                        if let Some((d, x, y, z)) = fits_u16(dst.at, v as usize, s as usize, other)
                        {
                            self.kill_at(mpos);
                            self.push(Op::FMulAddS4 {
                                dst: d,
                                v: x,
                                s: y,
                                c: z,
                            });
                            return;
                        }
                    }
                    _ => {}
                }
            }
        }

        if dst.n == 1 {
            // Immediate constant folds for scalar float arithmetic.
            if matches!(
                op,
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div
            ) && let Some(bits) = self.const_word(b)
            {
                self.retire_const_if_single_use(b);
                let inst = match op {
                    BinaryOp::Add => Op::FAddImm1 {
                        dst: dst.at as u32,
                        a: la.at as u32,
                        bits,
                    },
                    BinaryOp::Sub => Op::FSubImm1 {
                        dst: dst.at as u32,
                        a: la.at as u32,
                        bits,
                    },
                    BinaryOp::Mul => Op::FMulImm1 {
                        dst: dst.at as u32,
                        a: la.at as u32,
                        bits,
                    },
                    BinaryOp::Div => Op::FDivImm1 {
                        dst: dst.at as u32,
                        a: la.at as u32,
                        bits,
                    },
                    _ => unreachable!(),
                };
                self.push(inst);
                return;
            }
            if matches!(op, BinaryOp::Add | BinaryOp::Mul)
                && let Some(bits) = self.const_word(a)
            {
                self.retire_const_if_single_use(a);
                let inst = match op {
                    BinaryOp::Add => Op::FAddImm1 {
                        dst: dst.at as u32,
                        a: lb.at as u32,
                        bits,
                    },
                    BinaryOp::Mul => Op::FMulImm1 {
                        dst: dst.at as u32,
                        a: lb.at as u32,
                        bits,
                    },
                    _ => unreachable!(),
                };
                self.push(inst);
                return;
            }

            let (da, aa, bb) = (dst.at as u32, la.at as u32, lb.at as u32);
            let inst = match op {
                BinaryOp::Add => Op::FAdd1 {
                    dst: da,
                    a: aa,
                    b: bb,
                },
                BinaryOp::Sub => Op::FSub1 {
                    dst: da,
                    a: aa,
                    b: bb,
                },
                BinaryOp::Mul => {
                    let pc = self.push(Op::FMul1 {
                        dst: da,
                        a: aa,
                        b: bb,
                    });
                    self.pending_mul = Some((id.0, pc, PendingMul::Scalar { a: aa, b: bb }));
                    return;
                }
                BinaryOp::Div => Op::FDiv1 {
                    dst: da,
                    a: aa,
                    b: bb,
                },
                _ => Op::FRem1 {
                    dst: da,
                    a: aa,
                    b: bb,
                },
            };
            self.push(inst);
            return;
        }

        // Unrolled Vec2 / Vec3 / Vec4 fast opcodes.
        let (da, aa, bb) = (dst.at as u32, la.at as u32, lb.at as u32);
        match (dst.n, op, sa, sb) {
            (2, BinaryOp::Add, 1, 1) => {
                self.push(Op::FAdd2 {
                    dst: da,
                    a: aa,
                    b: bb,
                });
                return;
            }
            (2, BinaryOp::Sub, 1, 1) => {
                self.push(Op::FSub2 {
                    dst: da,
                    a: aa,
                    b: bb,
                });
                return;
            }
            (2, BinaryOp::Mul, 1, 1) => {
                self.push(Op::FMul2 {
                    dst: da,
                    a: aa,
                    b: bb,
                });
                return;
            }
            (2, BinaryOp::Div, 1, 1) => {
                self.push(Op::FDiv2 {
                    dst: da,
                    a: aa,
                    b: bb,
                });
                return;
            }
            (2, BinaryOp::Add, 1, 0) => {
                self.push(Op::FAddS2 {
                    dst: da,
                    v: aa,
                    s: bb,
                });
                return;
            }
            (2, BinaryOp::Add, 0, 1) => {
                self.push(Op::FAddS2 {
                    dst: da,
                    v: bb,
                    s: aa,
                });
                return;
            }
            (2, BinaryOp::Sub, 1, 0) => {
                self.push(Op::FSubS2 {
                    dst: da,
                    v: aa,
                    s: bb,
                });
                return;
            }
            (2, BinaryOp::Mul, 1, 0) => {
                self.push(Op::FMulS2 {
                    dst: da,
                    v: aa,
                    s: bb,
                });
                return;
            }
            (2, BinaryOp::Mul, 0, 1) => {
                self.push(Op::FMulS2 {
                    dst: da,
                    v: bb,
                    s: aa,
                });
                return;
            }
            (3, BinaryOp::Add, 1, 1) => {
                self.push(Op::FAdd3 {
                    dst: da,
                    a: aa,
                    b: bb,
                });
                return;
            }
            (3, BinaryOp::Add, 1, 0) => {
                self.push(Op::FAddS3 {
                    dst: da,
                    v: aa,
                    s: bb,
                });
                return;
            }
            (3, BinaryOp::Add, 0, 1) => {
                self.push(Op::FAddS3 {
                    dst: da,
                    v: bb,
                    s: aa,
                });
                return;
            }
            (3, BinaryOp::Sub, 1, 0) => {
                self.push(Op::FSubS3 {
                    dst: da,
                    v: aa,
                    s: bb,
                });
                return;
            }
            (3, BinaryOp::Sub, 1, 1) => {
                self.push(Op::FSub3 {
                    dst: da,
                    a: aa,
                    b: bb,
                });
                return;
            }
            (3, BinaryOp::Mul, 1, 1) => {
                let pc = self.push(Op::FMul3 {
                    dst: da,
                    a: aa,
                    b: bb,
                });
                self.pending_mul = Some((id.0, pc, PendingMul::Vec3 { a: aa, b: bb }));
                return;
            }
            (3, BinaryOp::Div, 1, 1) => {
                self.push(Op::FDiv3 {
                    dst: da,
                    a: aa,
                    b: bb,
                });
                return;
            }
            (3, BinaryOp::Mul, 1, 0) => {
                let pc = self.push(Op::FMulS3 {
                    dst: da,
                    v: aa,
                    s: bb,
                });
                self.pending_mul = Some((id.0, pc, PendingMul::Vec3Scalar { v: aa, s: bb }));
                return;
            }
            (3, BinaryOp::Mul, 0, 1) => {
                let pc = self.push(Op::FMulS3 {
                    dst: da,
                    v: bb,
                    s: aa,
                });
                self.pending_mul = Some((id.0, pc, PendingMul::Vec3Scalar { v: bb, s: aa }));
                return;
            }
            (4, BinaryOp::Add, 1, 1) => {
                self.push(Op::FAdd4 {
                    dst: da,
                    a: aa,
                    b: bb,
                });
                return;
            }
            (4, BinaryOp::Sub, 1, 1) => {
                self.push(Op::FSub4 {
                    dst: da,
                    a: aa,
                    b: bb,
                });
                return;
            }
            (4, BinaryOp::Mul, 1, 1) => {
                let pc = self.push(Op::FMul4 {
                    dst: da,
                    a: aa,
                    b: bb,
                });
                self.pending_mul = Some((id.0, pc, PendingMul::Vec4 { a: aa, b: bb }));
                return;
            }
            (4, BinaryOp::Div, 1, 1) => {
                self.push(Op::FDiv4 {
                    dst: da,
                    a: aa,
                    b: bb,
                });
                return;
            }
            (4, BinaryOp::Mul, 1, 0) => {
                let pc = self.push(Op::FMulS4 {
                    dst: da,
                    v: aa,
                    s: bb,
                });
                self.pending_mul = Some((id.0, pc, PendingMul::Vec4Scalar { v: aa, s: bb }));
                return;
            }
            (4, BinaryOp::Mul, 0, 1) => {
                let pc = self.push(Op::FMulS4 {
                    dst: da,
                    v: bb,
                    s: aa,
                });
                self.pending_mul = Some((id.0, pc, PendingMul::Vec4Scalar { v: bb, s: aa }));
                return;
            }
            _ => {}
        }

        let f: F2 = match op {
            BinaryOp::Add => |a, b| a + b,
            BinaryOp::Sub => |a, b| a - b,
            BinaryOp::Mul => |a, b| a * b,
            BinaryOp::Div => |a, b| a / b,
            _ => |a, b| a % b,
        };
        self.push_misc(MiscOp::FBin {
            f,
            dst: dst.at,
            a: la.at,
            sa,
            b: lb.at,
            sb,
            n: dst.n,
        });
    }

    fn emit_match(
        &mut self,
        id: ValueId,
        ty: Type,
        scrutinee: &ValueId,
        arms: &[(Vec<i32>, Block)],
        otherwise: &Block,
    ) {
        let dst = self.define(id, ty);
        let scr_slot = self.loc(scrutinee).at as u32;

        if arms.is_empty() {
            self.emit_instructions(&otherwise.body);
            let res = self.loc(&otherwise.result).at;
            self.emit_copy(dst.at, res, dst.n);
            return;
        }

        // Fast path 1: pure-constant dense `Match` lowered to an O(1) zero-branch
        // word table in `words_pool` (skip when tracing so arm bindings materialize).
        if !self.for_trace
            && let Some((lo, span, table_words)) =
                self.try_const_match_table(dst.n, arms, otherwise)
        {
            let data_off = self.push_words(&table_words);
            let table_idx = self.const_tables.len() as u32;
            self.const_tables.push(ConstTable {
                lo,
                span: span as u32,
                stride: dst.n as u16,
                data_off,
            });
            if dst.n == 1 {
                self.push(Op::ConstTable1 {
                    dst: dst.at as u32,
                    scrutinee: scr_slot,
                    table: table_idx,
                });
            } else {
                self.push(Op::ConstTableN {
                    dst: dst.at as u32,
                    scrutinee: scr_slot,
                    table: table_idx,
                });
            }
            return;
        }

        // Collect unique key -> arm_index mappings (first arm wins).
        let mut seen = HashMap::<i32, usize>::new();
        let mut lo = i32::MAX;
        let mut hi = i32::MIN;
        for (arm_idx, (values, _)) in arms.iter().enumerate() {
            for &v in values {
                if seen.entry(v).or_insert(arm_idx) == &arm_idx {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
        }
        if seen.is_empty() {
            self.emit_instructions(&otherwise.body);
            let res = self.loc(&otherwise.result).at;
            self.emit_copy(dst.at, res, dst.n);
            return;
        }

        let span_i64 = i64::from(hi) - i64::from(lo) + 1;
        let dense = span_i64 <= 4096 && (span_i64 as usize) <= seen.len() * 4 + 32;

        let table_idx = if dense {
            let idx = self.jump_tables.len();
            self.jump_tables.push(JumpTable {
                lo,
                default_pc: 0,
                targets: vec![0; span_i64 as usize],
            });
            self.push(Op::JumpTable {
                scrutinee: scr_slot,
                table: idx as u32,
            });
            idx
        } else {
            let idx = self.sparse_matches.len();
            self.sparse_matches.push(SparseMatch {
                default_pc: 0,
                entries: Vec::new(),
            });
            self.push(Op::SparseMatch {
                scrutinee: scr_slot,
                table: idx as u32,
            });
            idx
        };

        let mut arm_pcs = Vec::with_capacity(arms.len());
        let mut end_jumps = Vec::with_capacity(arms.len());
        for (_, block) in arms {
            arm_pcs.push(self.code.len() as u32);
            self.emit_instructions(&block.body);
            let res = self.loc(&block.result).at;
            self.emit_copy(dst.at, res, dst.n);
            end_jumps.push(self.push(Op::Jump { target: 0 }));
        }

        let default_pc = self.code.len() as u32;
        self.emit_instructions(&otherwise.body);
        let else_res = self.loc(&otherwise.result).at;
        self.emit_copy(dst.at, else_res, dst.n);

        let end_pc = self.code.len() as u32;
        for jmp in end_jumps {
            patch_target(&mut self.code[jmp], end_pc);
        }

        if dense {
            let jt = &mut self.jump_tables[table_idx];
            jt.default_pc = default_pc;
            jt.targets.fill(default_pc);
            for (val, arm_idx) in seen {
                let offset = (i64::from(val) - i64::from(lo)) as usize;
                jt.targets[offset] = arm_pcs[arm_idx];
            }
        } else {
            let mut entries: Vec<(i32, u32)> = seen
                .into_iter()
                .map(|(val, arm_idx)| (val, arm_pcs[arm_idx]))
                .collect();
            entries.sort_unstable_by_key(|(k, _)| *k);
            let sm = &mut self.sparse_matches[table_idx];
            sm.default_pc = default_pc;
            sm.entries = entries;
        }
    }

    /// Evaluates a pure-constant dense `Op::Match` into `(lo, span, words)`
    /// where `words` has `span * stride` entries plus one trailing default entry.
    fn try_const_match_table(
        &self,
        stride: usize,
        arms: &[(Vec<i32>, Block)],
        otherwise: &Block,
    ) -> Option<(i32, usize, Vec<u32>)> {
        if stride == 0 || stride > 16 {
            return None;
        }
        let mut lo = i32::MAX;
        let mut hi = i32::MIN;
        let mut total = 0usize;
        for (values, _) in arms {
            for &v in values {
                lo = lo.min(v);
                hi = hi.max(v);
                total += 1;
            }
        }
        if total < 2 {
            return None;
        }
        let span_i64 = i64::from(hi) - i64::from(lo) + 1;
        if !(2..=512).contains(&span_i64) || (span_i64 as usize) > total * 4 + 16 {
            return None;
        }
        let span = span_i64 as usize;

        let default_words = self.eval_const_block(otherwise)?;
        if default_words.len() != stride {
            return None;
        }
        let mut arm_words = Vec::with_capacity(arms.len());
        for (_, block) in arms {
            let w = self.eval_const_block(block)?;
            if w.len() != stride {
                return None;
            }
            arm_words.push(w);
        }

        let mut words = Vec::with_capacity((span + 1) * stride);
        for _ in 0..span {
            words.extend_from_slice(&default_words);
        }
        words.extend_from_slice(&default_words);
        // Reverse order ensures first arm wins on duplicate keys.
        for ((values, _), aw) in arms.iter().zip(&arm_words).rev() {
            for &v in values {
                let idx = (i64::from(v) - i64::from(lo)) as usize;
                let off = idx * stride;
                words[off..off + stride].copy_from_slice(aw);
            }
        }
        Some((lo, span, words))
    }

    fn eval_const_block(&self, block: &Block) -> Option<Vec<u32>> {
        let mut locals: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut local_types: HashMap<u32, Type> = HashMap::new();
        fn lookup<'a>(
            id: &ValueId,
            locals: &'a HashMap<u32, Vec<u32>>,
            outer: &'a HashMap<u32, Vec<u32>>,
        ) -> Option<&'a [u32]> {
            locals
                .get(&id.0)
                .or_else(|| outer.get(&id.0))
                .map(Vec::as_slice)
        }
        let lookup_ty = |id: &ValueId, local_types: &HashMap<u32, Type>| -> Option<Type> {
            local_types
                .get(&id.0)
                .copied()
                .or_else(|| self.types.get(id.0 as usize).copied())
        };
        for inst in &block.body {
            let words = match &inst.op {
                IrOp::Const(value) => value.words(),
                IrOp::Construct(parts) => {
                    let float_vec = inst.ty.components().is_some();
                    let mut out = Vec::new();
                    for part in parts {
                        let pw = lookup(part, &locals, &self.constants)?;
                        if float_vec {
                            match lookup_ty(part, &local_types)? {
                                Type::Float => out.extend_from_slice(pw),
                                Type::Int | Type::Bool => {
                                    out.push((*pw.first()? as i32 as f32).to_bits());
                                }
                                _ => return None,
                            }
                        } else {
                            out.extend_from_slice(pw);
                        }
                    }
                    out
                }
                IrOp::Extract(source, component) => {
                    let sw = lookup(source, &locals, &self.constants)?;
                    let st = lookup_ty(source, &local_types)?;
                    let n = self.shared.words_of(inst.ty);
                    let offset = match st {
                        Type::Struct(index) => {
                            self.shared.structs[index as usize].field_offsets[*component as usize]
                        }
                        _ => *component as usize * n,
                    };
                    sw.get(offset..offset + n)?.to_vec()
                }
                IrOp::Unary(UnaryOp::Neg, a) => {
                    let aw = lookup(a, &locals, &self.constants)?;
                    let at = lookup_ty(a, &local_types)?;
                    if at == Type::Int || at.int_components().is_some() {
                        let mut out = Vec::with_capacity(aw.len());
                        for &w in aw {
                            out.push((w as i32).checked_neg()? as u32);
                        }
                        out
                    } else if at == Type::Float || at.components().is_some() {
                        aw.iter().map(|&w| (-f32::from_bits(w)).to_bits()).collect()
                    } else {
                        return None;
                    }
                }
                _ => return None,
            };
            local_types.insert(inst.id.0, inst.ty);
            locals.insert(inst.id.0, words);
        }
        lookup(&block.result, &locals, &self.constants).map(ToOwned::to_owned)
    }

    fn emit_intrinsic(&mut self, intrinsic: Intrinsic, args: &[ValueId], dst: Loc, ty: Type) {
        if intrinsic == Intrinsic::StopGrad {
            self.emit_copy(dst.at, self.loc(&args[0]).at, dst.n);
            return;
        }
        let wide = args.iter().any(|arg| self.ty(arg).is_64bit());
        let conversion = matches!(
            intrinsic,
            Intrinsic::ToFloat | Intrinsic::ToInt | Intrinsic::ToDouble | Intrinsic::ToLong
        );
        if conversion {
            let (from, to) = (self.ty(&args[0]), ty);
            if from.is_64bit() || to.is_64bit() {
                self.push_misc(MiscOp::Convert {
                    from: lane(from),
                    to: lane(to),
                    dst: dst.at,
                    src: self.loc(&args[0]).at,
                    n: lanes_of(from),
                });
                return;
            }
        } else if wide {
            let misc = self.intrinsic64(intrinsic, args, dst, ty);
            self.push_misc(misc);
            return;
        }

        let n = dst.n;
        let loc = |i: usize| self.loc(&args[i]).at;
        let is_int = |i: usize| {
            self.ty(&args[i]) == Type::Int || self.ty(&args[i]).int_components().is_some()
        };

        // Fast scalar inline opcodes (zero indirect fn pointers, zero inner loops).
        if n == 1 {
            let d = dst.at as u32;
            match intrinsic {
                Intrinsic::Abs if !is_int(0) => {
                    self.push(Op::FAbs1 {
                        dst: d,
                        src: loc(0) as u32,
                    });
                    return;
                }
                Intrinsic::Abs => {
                    self.push(Op::IAbs1 {
                        dst: d,
                        src: loc(0) as u32,
                    });
                    return;
                }
                Intrinsic::Sqrt => {
                    self.push(Op::FSqrt1 {
                        dst: d,
                        src: loc(0) as u32,
                    });
                    return;
                }
                Intrinsic::Floor => {
                    self.push(Op::FFloor1 {
                        dst: d,
                        src: loc(0) as u32,
                    });
                    return;
                }
                Intrinsic::Ceil => {
                    self.push(Op::FCeil1 {
                        dst: d,
                        src: loc(0) as u32,
                    });
                    return;
                }
                Intrinsic::Fract => {
                    self.push(Op::FFract1 {
                        dst: d,
                        src: loc(0) as u32,
                    });
                    return;
                }
                Intrinsic::Sin => {
                    self.push(Op::FSin1 {
                        dst: d,
                        src: loc(0) as u32,
                    });
                    return;
                }
                Intrinsic::Cos => {
                    self.push(Op::FCos1 {
                        dst: d,
                        src: loc(0) as u32,
                    });
                    return;
                }
                Intrinsic::Exp => {
                    self.push(Op::FExp1 {
                        dst: d,
                        src: loc(0) as u32,
                    });
                    return;
                }
                Intrinsic::Log => {
                    self.push(Op::FLog1 {
                        dst: d,
                        src: loc(0) as u32,
                    });
                    return;
                }
                Intrinsic::Min if is_int(0) => {
                    self.push(Op::IMin1 {
                        dst: d,
                        a: loc(0) as u32,
                        b: loc(1) as u32,
                    });
                    return;
                }
                Intrinsic::Max if is_int(0) => {
                    self.push(Op::IMax1 {
                        dst: d,
                        a: loc(0) as u32,
                        b: loc(1) as u32,
                    });
                    return;
                }
                Intrinsic::Min => {
                    self.push(Op::FMin1 {
                        dst: d,
                        a: loc(0) as u32,
                        b: loc(1) as u32,
                    });
                    return;
                }
                Intrinsic::Max => {
                    self.push(Op::FMax1 {
                        dst: d,
                        a: loc(0) as u32,
                        b: loc(1) as u32,
                    });
                    return;
                }
                Intrinsic::AddWrap => {
                    self.push(Op::IAdd1Fast {
                        dst: d,
                        a: loc(0) as u32,
                        b: loc(1) as u32,
                    });
                    return;
                }
                Intrinsic::SubWrap => {
                    self.push(Op::ISub1Fast {
                        dst: d,
                        a: loc(0) as u32,
                        b: loc(1) as u32,
                    });
                    return;
                }
                Intrinsic::MulWrap => {
                    self.push(Op::IMul1Fast {
                        dst: d,
                        a: loc(0) as u32,
                        b: loc(1) as u32,
                    });
                    return;
                }
                Intrinsic::Step => {
                    self.push(Op::FStep1 {
                        dst: d,
                        edge: loc(0) as u32,
                        x: loc(1) as u32,
                    });
                    return;
                }
                Intrinsic::Pow => {
                    self.push(Op::FPow1 {
                        dst: d,
                        a: loc(0) as u32,
                        b: loc(1) as u32,
                    });
                    return;
                }
                Intrinsic::Atan2 => {
                    self.push(Op::FAtan2 {
                        dst: d,
                        y: loc(0) as u32,
                        x: loc(1) as u32,
                    });
                    return;
                }
                Intrinsic::ToFloat => {
                    self.push(Op::ToFloat1 {
                        dst: d,
                        src: loc(0) as u32,
                    });
                    return;
                }
                Intrinsic::ToInt if is_int(0) || self.ty(&args[0]) == Type::Bool => {
                    self.emit_copy(dst.at, loc(0), 1);
                    return;
                }
                Intrinsic::ToInt => {
                    self.push(Op::ToInt1 {
                        dst: d,
                        src: loc(0) as u32,
                    });
                    return;
                }
                Intrinsic::Bits | Intrinsic::FromBits => {
                    self.emit_copy(dst.at, loc(0), 1);
                    return;
                }
                Intrinsic::Clamp if is_int(0) => {
                    if let Some((dd, v, lo, hi)) = fits_u16(dst.at, loc(0), loc(1), loc(2)) {
                        self.push(Op::IClamp1 { dst: dd, v, lo, hi });
                        return;
                    }
                }
                Intrinsic::Clamp => {
                    if let Some((dd, v, lo, hi)) = fits_u16(dst.at, loc(0), loc(1), loc(2)) {
                        self.push(Op::FClamp1 { dst: dd, v, lo, hi });
                        return;
                    }
                }
                Intrinsic::Mix => {
                    if let Some((dd, a, b, t)) = fits_u16(dst.at, loc(0), loc(1), loc(2)) {
                        self.push(Op::FMix1 { dst: dd, a, b, t });
                        return;
                    }
                }
                Intrinsic::Smoothstep => {
                    if let Some((dd, lo, hi, x)) = fits_u16(dst.at, loc(0), loc(1), loc(2)) {
                        self.push(Op::FSmoothstep1 { dst: dd, lo, hi, x });
                        return;
                    }
                }
                Intrinsic::Fma => {
                    if let Some((dd, a, b, c)) = fits_u16(dst.at, loc(0), loc(1), loc(2)) {
                        self.push(Op::FFma1 { dst: dd, a, b, c });
                        return;
                    }
                }
                _ => {}
            }
        }

        let imap1 = |f: fn(i32) -> i32| MiscOp::IMap1 {
            f,
            dst: dst.at,
            src: loc(0),
            n,
        };
        let imap2 = |f: fn(i32, i32) -> i32| MiscOp::IMap2 {
            f,
            dst: dst.at,
            a: loc(0),
            sa: self.stride(&args[0], n),
            b: loc(1),
            sb: self.stride(&args[1], n),
            n,
        };
        let map1 = |f: F1| MiscOp::Map1 {
            f,
            dst: dst.at,
            src: loc(0),
            n,
        };
        let map2 = |f: F2| MiscOp::Map2 {
            f,
            dst: dst.at,
            a: loc(0),
            sa: self.stride(&args[0], n),
            b: loc(1),
            sb: self.stride(&args[1], n),
            n,
        };
        let map3 = |f: F3| MiscOp::Map3 {
            f,
            dst: dst.at,
            a: loc(0),
            sa: self.stride(&args[0], n),
            b: loc(1),
            sb: self.stride(&args[1], n),
            c: loc(2),
            sc: self.stride(&args[2], n),
            n,
        };

        let misc = match intrinsic {
            Intrinsic::ToDouble | Intrinsic::ToLong => {
                unreachable!("a conversion to a 64-bit kind is a `Convert`")
            }
            Intrinsic::Floor => map1(f32::floor),
            Intrinsic::Ceil => map1(f32::ceil),
            Intrinsic::Round => map1(f32::round_ties_even),
            Intrinsic::Sign if is_int(0) => imap1(i32::signum),
            Intrinsic::Sign => map1(|v| {
                if v > 0.0 {
                    1.0
                } else if v < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }),
            Intrinsic::Fract => map1(|v| v - v.floor()),
            Intrinsic::Abs if is_int(0) => imap1(i32::wrapping_abs),
            Intrinsic::Abs => map1(f32::abs),
            Intrinsic::Sqrt => map1(f32::sqrt),
            Intrinsic::Sin => map1(entelechy_ir::math::sin_f32),
            Intrinsic::Cos => map1(entelechy_ir::math::cos_f32),
            Intrinsic::Tan => map1(entelechy_ir::math::tan_f32),
            Intrinsic::Asin => map1(entelechy_ir::math::asin_f32),
            Intrinsic::Acos => map1(entelechy_ir::math::acos_f32),
            Intrinsic::Atan => map1(entelechy_ir::math::atan_f32),
            Intrinsic::Exp => map1(entelechy_ir::math::exp_f32),
            Intrinsic::Log => map1(entelechy_ir::math::log_f32),
            Intrinsic::Min if is_int(0) => imap2(i32::min),
            Intrinsic::Max if is_int(0) => imap2(i32::max),
            Intrinsic::Min => map2(entelechy_rules::min_f32),
            Intrinsic::Max => map2(entelechy_rules::max_f32),
            Intrinsic::AddWrap => imap2(i32::wrapping_add),
            Intrinsic::SubWrap => imap2(i32::wrapping_sub),
            Intrinsic::MulWrap => imap2(i32::wrapping_mul),
            Intrinsic::Clamp if is_int(0) => MiscOp::IClamp {
                dst: dst.at,
                v: loc(0),
                low: loc(1),
                sl: self.stride(&args[1], n),
                high: loc(2),
                sh: self.stride(&args[2], n),
                n,
            },
            Intrinsic::Clamp => map3(|v, low, high| {
                entelechy_rules::min_f32(entelechy_rules::max_f32(v, low), high)
            }),
            Intrinsic::Mix => map3(|a, b, t| a + (b - a) * t),
            Intrinsic::ToFloat => MiscOp::ToFloat {
                dst: dst.at,
                src: loc(0),
                n,
            },
            Intrinsic::ToInt if is_int(0) || self.ty(&args[0]) == Type::Bool => {
                self.emit_copy(dst.at, loc(0), 1);
                return;
            }
            Intrinsic::ToInt => MiscOp::ToInt {
                dst: dst.at,
                src: loc(0),
                n,
            },
            Intrinsic::Pow => map2(entelechy_ir::math::pow_f32),
            Intrinsic::Step => map2(|edge, x| if x >= edge { 1.0 } else { 0.0 }),
            Intrinsic::Smoothstep => map3(|low, high, x| {
                let t = entelechy_rules::min_f32(
                    entelechy_rules::max_f32((x - low) / (high - low), 0.0),
                    1.0,
                );
                t * t * (3.0 - 2.0 * t)
            }),
            Intrinsic::Atan2 => {
                self.push(Op::FAtan2 {
                    dst: dst.at as u32,
                    y: loc(0) as u32,
                    x: loc(1) as u32,
                });
                return;
            }
            Intrinsic::Trunc => map1(f32::trunc),
            Intrinsic::Exp2 => map1(entelechy_ir::math::exp2_f32),
            Intrinsic::Log2 => map1(entelechy_ir::math::log2_f32),
            Intrinsic::Sinh => map1(entelechy_ir::math::sinh_f32),
            Intrinsic::Cosh => map1(entelechy_ir::math::cosh_f32),
            Intrinsic::Tanh => map1(entelechy_ir::math::tanh_f32),
            Intrinsic::Fma => map3(|a, b, c| a.mul_add(b, c)),
            Intrinsic::Popcount => imap1(|x| x.count_ones() as i32),
            Intrinsic::Clz => imap1(|x| x.leading_zeros() as i32),
            Intrinsic::Ctz => imap1(|x| x.trailing_zeros() as i32),
            Intrinsic::Rotl => imap2(|x, s| x.rotate_left((s & 31) as u32)),
            Intrinsic::Rotr => imap2(|x, s| x.rotate_right((s & 31) as u32)),
            Intrinsic::Ult => imap2(|a, b| ((a as u32) < (b as u32)) as i32),
            Intrinsic::Udiv => MiscOp::IMap2Checked {
                f: |a, b| {
                    if b == 0 {
                        Err(ArithmeticError::DivisionByZero)
                    } else {
                        Ok(((a as u32) / (b as u32)) as i32)
                    }
                },
                dst: dst.at,
                a: loc(0),
                b: loc(1),
            },
            Intrinsic::Urem => MiscOp::IMap2Checked {
                f: |a, b| {
                    if b == 0 {
                        Err(ArithmeticError::DivisionByZero)
                    } else {
                        Ok(((a as u32) % (b as u32)) as i32)
                    }
                },
                dst: dst.at,
                a: loc(0),
                b: loc(1),
            },
            Intrinsic::Mulhi => imap2(|a, b| ((a as i64 * b as i64) >> 32) as i32),
            Intrinsic::Umulhi => imap2(|a, b| ((a as u32 as u64 * b as u32 as u64) >> 32) as i32),
            Intrinsic::Bits | Intrinsic::FromBits => {
                self.emit_copy(dst.at, loc(0), n);
                return;
            }
            Intrinsic::StopGrad => unreachable!("stop_grad handled above"),
        };
        self.push_misc(misc);
    }

    fn note_constant(&mut self, instruction: &Instruction) {
        let words = match &instruction.op {
            IrOp::Const(value) => Some(value.words()),
            IrOp::Construct(parts)
                if instruction.ty.components().is_none()
                    && parts
                        .iter()
                        .all(|part| self.constants.contains_key(&part.0)) =>
            {
                Some(
                    parts
                        .iter()
                        .flat_map(|part| self.constants[&part.0].iter().copied())
                        .collect(),
                )
            }
            _ => None,
        };
        if let Some(words) = words {
            self.constants.insert(instruction.id.0, words);
        }
    }

    fn address(&self, id: &ValueId) -> Address {
        match self.ty(id) {
            Type::Int => Address::Int,
            Type::Float => Address::Float,
            Type::Vec2 => Address::Vec2,
            Type::Vec3 => Address::Vec3,
            _ => unreachable!("validation guarantees an address"),
        }
    }

    fn patch_loop_end(&mut self, header_pc: usize, end_pc: u32) {
        match &mut self.code[header_pc] {
            Op::LoopInitConst { end, .. } => *end = end_pc,
            Op::LoopInitBound { meta, .. } => {
                self.loop_bounds[*meta as usize].end_pc = end_pc;
            }
            Op::Misc { idx } => match &mut self.misc[*idx as usize] {
                MiscOp::LoopInitConstLarge { end, .. } | MiscOp::LoopInitBoundLarge { end, .. } => {
                    *end = end_pc;
                }
                _ => unreachable!("loop header misc"),
            },
            _ => unreachable!("loop header op"),
        }
    }

    /// Removes `Op::Nop` instructions produced by constant/mul/cmp folding and
    /// remaps every jump target, loop boundary, match table, and `Lanes` slice.
    fn compact_nops(&mut self) {
        let mut remap = Vec::with_capacity(self.code.len() + 1);
        let mut next = 0u32;
        for op in &self.code {
            remap.push(next);
            if !matches!(op, Op::Nop) {
                next += 1;
            }
        }
        remap.push(next);

        self.code.retain(|op| !matches!(op, Op::Nop));

        for op in &mut self.code {
            match op {
                Op::Jump { target }
                | Op::JumpIfFalse { target, .. }
                | Op::JumpIfTrue { target, .. }
                | Op::JmpIfIEqImmFalse { target, .. }
                | Op::JmpIfINeImmFalse { target, .. }
                | Op::JmpIfILtImmFalse { target, .. }
                | Op::JmpIfIGeImmFalse { target, .. }
                | Op::JmpIfILtFalse { target, .. }
                | Op::JmpIfILeFalse { target, .. }
                | Op::JmpIfIGtFalse { target, .. }
                | Op::JmpIfIGeFalse { target, .. }
                | Op::JmpIfIEqFalse { target, .. }
                | Op::JmpIfINeFalse { target, .. }
                | Op::JmpIfFLtFalse { target, .. }
                | Op::JmpIfFLeFalse { target, .. }
                | Op::JmpIfFGtFalse { target, .. }
                | Op::JmpIfFGeFalse { target, .. } => *target = remap[*target as usize],
                Op::LoopInitConst { end, .. } => *end = remap[*end as usize],
                Op::LoopNext { body, .. } => *body = remap[*body as usize],
                _ => {}
            }
        }
        for lb in &mut self.loop_bounds {
            lb.end_pc = remap[lb.end_pc as usize];
        }
        for jt in &mut self.jump_tables {
            jt.default_pc = remap[jt.default_pc as usize];
            for t in &mut jt.targets {
                *t = remap[*t as usize];
            }
        }
        for sm in &mut self.sparse_matches {
            sm.default_pc = remap[sm.default_pc as usize];
            for (_, t) in &mut sm.entries {
                *t = remap[*t as usize];
            }
        }
        for m in &mut self.misc {
            match m {
                MiscOp::LoopInitConstLarge { end, .. } | MiscOp::LoopInitBoundLarge { end, .. } => {
                    *end = remap[*end as usize];
                }
                MiscOp::Lanes(meta) => {
                    meta.start = remap[meta.start as usize];
                    meta.end = remap[meta.end as usize];
                }
                _ => {}
            }
        }
    }

    fn binary64(&self, op: BinaryOp, a: &ValueId, b: &ValueId, ty: Type, dst: Loc) -> MiscOp {
        let ta = self.ty(a);
        let (la, lb) = (self.loc(a).at, self.loc(b).at);
        let lanes = lanes_of(ty);
        let (sa, sb) = (self.lane_stride(a, lanes), self.lane_stride(b, lanes));
        let double = ta.scalar() == Some(Type::Double);
        match op {
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual
                if double =>
            {
                MiscOp::DCmp {
                    op,
                    dst: dst.at,
                    a: la,
                    b: lb,
                }
            }
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
                MiscOp::LCmp {
                    op,
                    dst: dst.at,
                    a: la,
                    b: lb,
                }
            }
            BinaryOp::Equal | BinaryOp::NotEqual if double => MiscOp::DEq {
                dst: dst.at,
                a: la,
                b: lb,
                n: lanes_of(ta),
                negate: op == BinaryOp::NotEqual,
            },
            BinaryOp::Equal | BinaryOp::NotEqual => MiscOp::IEq {
                dst: dst.at,
                a: la,
                b: lb,
                n: self.loc(a).n,
                negate: op == BinaryOp::NotEqual,
            },
            _ if double => MiscOp::DMap2 {
                f: match op {
                    BinaryOp::Add => |a, b| a + b,
                    BinaryOp::Sub => |a, b| a - b,
                    BinaryOp::Mul => |a, b| a * b,
                    BinaryOp::Div => |a, b| a / b,
                    _ => |a, b| a % b,
                },
                dst: dst.at,
                a: la,
                sa,
                b: lb,
                sb,
                n: lanes,
            },
            _ => MiscOp::LBin {
                op,
                dst: dst.at,
                a: la,
                sa,
                b: lb,
                sb,
                n: lanes,
            },
        }
    }

    fn intrinsic64(&self, intrinsic: Intrinsic, args: &[ValueId], dst: Loc, ty: Type) -> MiscOp {
        let lanes = lanes_of(ty);
        let loc = |i: usize| self.loc(&args[i]).at;
        let stride = |i: usize| self.lane_stride(&args[i], lanes);
        let long = self.ty(&args[0]).scalar() == Some(Type::Long);
        let map1 = |f: D1| MiscOp::DMap1 {
            f,
            dst: dst.at,
            src: loc(0),
            n: lanes,
        };
        let map2 = |f: D2| MiscOp::DMap2 {
            f,
            dst: dst.at,
            a: loc(0),
            sa: stride(0),
            b: loc(1),
            sb: stride(1),
            n: lanes,
        };
        let map3 = |f: D3| MiscOp::DMap3 {
            f,
            dst: dst.at,
            a: loc(0),
            sa: stride(0),
            b: loc(1),
            sb: stride(1),
            c: loc(2),
            sc: stride(2),
            n: lanes,
        };
        let lmap1 = |f: fn(i64) -> i64| MiscOp::LMap1 {
            f,
            dst: dst.at,
            src: loc(0),
            n: lanes,
        };
        let lmap2 = |f: fn(i64, i64) -> i64| MiscOp::LMap2 {
            f,
            dst: dst.at,
            a: loc(0),
            sa: stride(0),
            b: loc(1),
            sb: stride(1),
            n: lanes,
        };
        match intrinsic {
            Intrinsic::Abs if long => lmap1(i64::wrapping_abs),
            Intrinsic::Sign if long => lmap1(i64::signum),
            Intrinsic::Min if long => lmap2(i64::min),
            Intrinsic::Max if long => lmap2(i64::max),
            Intrinsic::AddWrap => lmap2(i64::wrapping_add),
            Intrinsic::SubWrap => lmap2(i64::wrapping_sub),
            Intrinsic::MulWrap => lmap2(i64::wrapping_mul),
            Intrinsic::Clamp if long => MiscOp::LMap3 {
                f: |v, low, high| v.max(low).min(high),
                dst: dst.at,
                a: loc(0),
                sa: stride(0),
                b: loc(1),
                sb: stride(1),
                c: loc(2),
                sc: stride(2),
                n: lanes,
            },
            Intrinsic::Floor => map1(f64::floor),
            Intrinsic::Ceil => map1(f64::ceil),
            Intrinsic::Round => map1(f64::round_ties_even),
            Intrinsic::Sign => map1(|v| {
                if v > 0.0 {
                    1.0
                } else if v < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }),
            Intrinsic::Fract => map1(|v| v - v.floor()),
            Intrinsic::Abs => map1(f64::abs),
            Intrinsic::Sqrt => map1(f64::sqrt),
            Intrinsic::Sin => map1(f64::sin),
            Intrinsic::Cos => map1(f64::cos),
            Intrinsic::Tan => map1(f64::tan),
            Intrinsic::Asin => map1(f64::asin),
            Intrinsic::Acos => map1(f64::acos),
            Intrinsic::Atan => map1(f64::atan),
            Intrinsic::Exp => map1(f64::exp),
            Intrinsic::Log => map1(f64::ln),
            Intrinsic::Trunc => map1(f64::trunc),
            Intrinsic::Exp2 => map1(f64::exp2),
            Intrinsic::Log2 => map1(f64::log2),
            Intrinsic::Sinh => map1(f64::sinh),
            Intrinsic::Cosh => map1(f64::cosh),
            Intrinsic::Tanh => map1(f64::tanh),
            Intrinsic::Min => map2(entelechy_rules::min_f64),
            Intrinsic::Max => map2(entelechy_rules::max_f64),
            Intrinsic::Pow => map2(f64::powf),
            Intrinsic::Atan2 => map2(f64::atan2),
            Intrinsic::Step => map2(|edge, x| if x >= edge { 1.0 } else { 0.0 }),
            #[allow(clippy::manual_clamp)]
            Intrinsic::Clamp => map3(|v, low, high| {
                entelechy_rules::min_f64(entelechy_rules::max_f64(v, low), high)
            }),
            Intrinsic::Mix => map3(|a, b, t| a + (b - a) * t),
            Intrinsic::Fma => map3(|a, b, c| a.mul_add(b, c)),
            Intrinsic::Smoothstep => map3(|low, high, x| {
                let t = entelechy_rules::min_f64(
                    entelechy_rules::max_f64((x - low) / (high - low), 0.0),
                    1.0,
                );
                t * t * (3.0 - 2.0 * t)
            }),
            other => unreachable!("`{}` takes no 64-bit value", other.name()),
        }
    }
}

fn patch_target(op: &mut Op, pc: u32) {
    match op {
        Op::Jump { target }
        | Op::JumpIfFalse { target, .. }
        | Op::JumpIfTrue { target, .. }
        | Op::JmpIfIEqImmFalse { target, .. }
        | Op::JmpIfINeImmFalse { target, .. }
        | Op::JmpIfILtImmFalse { target, .. }
        | Op::JmpIfIGeImmFalse { target, .. }
        | Op::JmpIfILtFalse { target, .. }
        | Op::JmpIfILeFalse { target, .. }
        | Op::JmpIfIGtFalse { target, .. }
        | Op::JmpIfIGeFalse { target, .. }
        | Op::JmpIfIEqFalse { target, .. }
        | Op::JmpIfINeFalse { target, .. }
        | Op::JmpIfFLtFalse { target, .. }
        | Op::JmpIfFLeFalse { target, .. }
        | Op::JmpIfFGtFalse { target, .. }
        | Op::JmpIfFGeFalse { target, .. } => *target = pc,
        _ => unreachable!("expected jump op to patch"),
    }
}

fn lanes_of(ty: Type) -> usize {
    ty.shape().map_or(1, |(_, n)| usize::from(n))
}

fn lane(ty: Type) -> Lane {
    match ty.scalar() {
        Some(Type::Int) => Lane::Int,
        Some(Type::Bool) => Lane::Bool,
        Some(Type::Double) => Lane::Double,
        Some(Type::Long) => Lane::Long,
        _ => Lane::Float,
    }
}
