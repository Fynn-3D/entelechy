//! 4-wide SPMD native SIMD code generator (ISPC-style `F32X4` / `I32X4`) for
//! Cranelift (`AArch64` NEON & `x86_64` SSE4.1+).
//!
//! Each 32-bit IR scalar (`Float`, `Int`, `Bool`) lowers to a 128-bit vector
//! register holding 4 horizontally adjacent elements (`x, x+1, x+2, x+3`),
//! while vectors/matrices/structs lower in SoA-in-registers layout (e.g.
//! `Vec3` = 3× `F32X4` with zero shuffle overhead).
//!
//! # Bit-Exact Contract & Speculative Trap Replay
//!
//! - Every floating-point operation matches scalar IEEE-754 semantics lane by
//!   lane (including NaN-giving-way `min`/`max`, exact `linear_axis`, and
//!   4-lane batched libm calls for transcendentals).
//! - Structured control flow (`Op::If`, `Op::Match`, `Op::Loop`) executes under
//!   a 4-lane `active_mask: I32X4` with coherent branch skipping (`vany_true`)
//!   and lane-freezing loop convergence.
//! - Integer faults (overflow / division by zero) are masked by `active_mask`
//!   into a single `trap` flag checked before storing each 4-element group. On
//!   a trap, the SIMD entry stops cleanly before writing that group and returns
//!   the exact count completed so the caller's scalar entry replays from that
//!   element and reports the exact first failing `(x, y)` coordinate.

use std::collections::HashMap;

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    AbiParam, AtomicRmwOp, BlockArg, FuncRef, InstBuilder, MemFlags, Signature, StackSlot,
    StackSlotData, StackSlotKind, Value, types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module as _};
use entelechy_abi::{Encoding, Type, encoding};
use entelechy_ir::{
    BinaryOp, Function, Instruction, Intrinsic, Mode, Module, Op, UnaryOp, Validated,
};

use crate::codegen::{CompileFailure, Imports, frame_bytes, word_types};
use crate::frame;
use crate::layout::{byte_size, field_offset, holds_wide};
use crate::offsets;

/// Operation tags for `entelechy_jit_unary4f`.
pub(crate) const UNARY4_SIN: i64 = 0;
pub(crate) const UNARY4_COS: i64 = 1;
pub(crate) const UNARY4_TAN: i64 = 2;
pub(crate) const UNARY4_ASIN: i64 = 3;
pub(crate) const UNARY4_ACOS: i64 = 4;
pub(crate) const UNARY4_ATAN: i64 = 5;
pub(crate) const UNARY4_EXP: i64 = 6;
pub(crate) const UNARY4_LOG: i64 = 7;
pub(crate) const UNARY4_EXP2: i64 = 8;
pub(crate) const UNARY4_LOG2: i64 = 9;
pub(crate) const UNARY4_SINH: i64 = 10;
pub(crate) const UNARY4_COSH: i64 = 11;
pub(crate) const UNARY4_TANH: i64 = 12;

/// Operation tags for `entelechy_jit_binary4f`.
pub(crate) const BINARY4_POW: i64 = 0;
pub(crate) const BINARY4_ATAN2: i64 = 1;
pub(crate) const BINARY4_FMOD: i64 = 2;

/// Runtime toggle (`ENTELECHY_JIT_SIMD=0` disables 4-wide SIMD for A/B tests).
pub(crate) fn simd_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ENTELECHY_JIT_SIMD").ok().as_deref() != Some("0"))
}

/// Returns whether `module` qualifies for 4-wide SPMD vectorization.
pub(crate) fn can_vectorize(module: &Validated) -> bool {
    if !simd_enabled() {
        return false;
    }
    if module.manifest.mode != Mode::Map {
        return false;
    }
    // Outputs must stay compact enough for clean register/L1 writeback.
    let out_words: usize = module
        .manifest
        .outputs
        .iter()
        .map(|p| p.ty.schema.value_words())
        .sum();
    if out_words == 0 || out_words > 64 {
        return false;
    }
    for port in module
        .manifest
        .inputs
        .iter()
        .chain(&module.manifest.outputs)
    {
        if holds_wide(module, port.element()) {
            return false;
        }
    }
    for param in &module.manifest.params {
        if holds_wide(module, param.ty) {
            return false;
        }
    }
    for func in &module.functions {
        if func.args.iter().any(|&ty| holds_wide(module, ty)) {
            return false;
        }
        let arg_lanes: usize = func.args.iter().map(|&t| word_types(module, t).len()).sum();
        if arg_lanes > 32 {
            return false;
        }
        if !body_vectorizable(module, &func.body, true) {
            return false;
        }
    }
    if !body_vectorizable(module, &module.entry.body, false) {
        return false;
    }
    // Profitability gate: long-tail divergent `until` loops carrying wide
    // structs (e.g. 1024-step voxel DDA carrying 11-word hit records) suffer
    // 4× wider NEON register spills and lockstep sky-ray stalls; keep scalar.
    if module
        .functions
        .iter()
        .chain(std::iter::once(&module.entry))
        .any(|f| has_divergent_wide_loop(module, &f.body))
    {
        return false;
    }
    // Leave exact stack-frame enforcement to Cranelift's measured `frame_bytes`
    // check after compilation; only pre-filter pathologically giant modules.
    frame::bound(module) <= frame::MAX_FRAME_BYTES.saturating_mul(8)
}

fn has_divergent_wide_loop(module: &Module, body: &[Instruction]) -> bool {
    for inst in body {
        if let Op::Loop {
            count,
            until: Some(_),
            ..
        } = &inst.op
            && *count >= 64
            && word_types(module, inst.ty).len() >= 8
        {
            return true;
        }
        for block in inst.op.blocks() {
            if has_divergent_wide_loop(module, &block.body) {
                return true;
            }
        }
    }
    false
}

/// Returns whether a short branch body is cheaper to execute branchlessly
/// under `active_mask` + `bitselect` than to guard with a `vany_true` jump.
fn is_tiny_branchless(body: &[Instruction]) -> bool {
    if body.len() > 3 {
        return false;
    }
    body.iter().all(|inst| {
        !matches!(
            inst.op,
            Op::Loop { .. }
                | Op::Call(..)
                | Op::If { .. }
                | Op::Match { .. }
                | Op::AtLinear(..)
                | Op::Subscript(..)
                | Op::Binary(BinaryOp::Div | BinaryOp::Rem, _, _)
                | Op::Intrinsic(
                    Intrinsic::Sin
                        | Intrinsic::Cos
                        | Intrinsic::Tan
                        | Intrinsic::Asin
                        | Intrinsic::Acos
                        | Intrinsic::Atan
                        | Intrinsic::Exp
                        | Intrinsic::Log
                        | Intrinsic::Exp2
                        | Intrinsic::Log2
                        | Intrinsic::Sinh
                        | Intrinsic::Cosh
                        | Intrinsic::Tanh
                        | Intrinsic::Pow
                        | Intrinsic::Atan2
                        | Intrinsic::Udiv
                        | Intrinsic::Urem,
                    _
                )
        )
    })
}

fn exact_small_int_f32(v: f32) -> Option<i32> {
    if v.is_finite() && v.fract() == 0.0 && (-16.0..=16.0).contains(&v) {
        Some(v as i32)
    } else {
        None
    }
}

fn body_vectorizable(module: &Module, body: &[Instruction], in_helper: bool) -> bool {
    for inst in body {
        if holds_wide(module, inst.ty) {
            return false;
        }
        if in_helper
            && matches!(
                &inst.op,
                Op::Sample(_) | Op::Coord | Op::Element | Op::Part { at: None, .. }
            )
        {
            return false;
        }
        match &inst.op {
            Op::Put(..)
            | Op::Emit(_)
            | Op::Exchange(..)
            | Op::Lanes { .. }
            | Op::Meet(_)
            | Op::Lane
            | Op::Each { .. }
            | Op::AtFiltered { .. }
            | Op::Clock => return false,
            Op::Intrinsic(Intrinsic::ToDouble | Intrinsic::ToLong, _) => return false,
            _ => {}
        }
        for block in inst.op.blocks() {
            if !body_vectorizable(module, &block.body, in_helper) {
                return false;
            }
        }
    }
    true
}

fn v4_type(t: types::Type) -> types::Type {
    match t {
        types::F32 => types::F32X4,
        types::I32 => types::I32X4,
        other => panic!("unexpected non-32-bit lane type in SIMD codegen: {other}"),
    }
}

fn v4_types(module: &Module, ty: Type) -> Vec<types::Type> {
    word_types(module, ty).into_iter().map(v4_type).collect()
}

/// Compiles `vf0..vfN` and `entry_simd` into `jit`, returning `Some(entry_id)`
/// when every function compiled within [`frame::MAX_FRAME_BYTES`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_into_module(
    module: &Validated,
    safety: &entelechy_ir::proof::SafetyFacts,
    jit: &mut JITModule,
    context: &mut cranelift_codegen::Context,
    fbc: &mut FunctionBuilderContext,
    imports: &Imports,
    ptr: types::Type,
    max_stride: usize,
    scalar_entry_bytes: Option<usize>,
) -> Result<Option<FuncId>, CompileFailure> {
    if !can_vectorize(module) {
        return Ok(None);
    }
    let call_conv = jit.target_config().default_call_conv;
    let sig = |params: &[types::Type], returns: &[types::Type]| {
        let mut s = Signature::new(call_conv);
        s.params = params.iter().map(|t| AbiParam::new(*t)).collect();
        s.returns = returns.iter().map(|t| AbiParam::new(*t)).collect();
        s
    };

    // Declare vectorized helpers `vf{index}(ctx, out_v4, trap_ptr, work_ptr, active_mask, args_v4...)`.
    let mut vfunctions = Vec::with_capacity(module.functions.len());
    for (index, function) in module.functions.iter().enumerate() {
        let mut params = vec![ptr, ptr, ptr, ptr, types::I32X4];
        for arg in &function.args {
            params.extend(v4_types(module, *arg));
        }
        let signature = sig(&params, &[]);
        let id = jit
            .declare_function(&format!("vf{index}"), Linkage::Local, &signature)
            .map_err(|e| CompileFailure::Fatal(format!("vf{index}: {e}")))?;
        vfunctions.push((id, signature));
    }

    // `entry_simd(ctx, x0, y, z, count, out0) -> done_elements (u32)`.
    let i = types::I32;
    let entry_sig = sig(&[ptr, i, i, i, i, ptr], &[i]);
    let entry_id = jit
        .declare_function("entry_simd", Linkage::Local, &entry_sig)
        .map_err(|e| CompileFailure::Fatal(format!("entry_simd: {e}")))?;

    let mut fn_bytes = Vec::with_capacity(module.functions.len());
    for (index, function) in module.functions.iter().enumerate() {
        context.func.signature = vfunctions[index].1.clone();
        {
            let builder = FunctionBuilder::new(&mut context.func, fbc);
            SimdFx::new(
                module,
                &safety.functions[index],
                jit,
                builder,
                imports,
                &vfunctions,
                ptr,
                max_stride,
            )
            .compile_helper(function);
        }
        jit.define_function(vfunctions[index].0, context)
            .map_err(|e| CompileFailure::Fatal(format!("vf{index}: {e}")))?;
        fn_bytes.push(frame_bytes(context));
        jit.clear_context(context);
    }

    context.func.signature = entry_sig;
    {
        let builder = FunctionBuilder::new(&mut context.func, fbc);
        SimdFx::new(
            module,
            &safety.entry,
            jit,
            builder,
            imports,
            &vfunctions,
            ptr,
            max_stride,
        )
        .compile_entry(&module.entry);
    }
    jit.define_function(entry_id, context)
        .map_err(|e| CompileFailure::Fatal(format!("entry_simd: {e}")))?;
    let entry_bytes = frame_bytes(context);
    jit.clear_context(context);

    // Enforce exact measured stack ceiling AND guard against severe 128-bit
    // NEON register-spill bloat relative to scalar codegen.
    let measured = (|| {
        Some(frame::Measured {
            functions: fn_bytes.into_iter().collect::<Option<Vec<_>>>()?,
            entry: entry_bytes?,
            init: 0,
            merge: 0,
        })
    })();
    if frame::refusal(module, measured.as_ref()).is_some() {
        return Ok(None);
    }
    if let (Some(simd_b), Some(scalar_b)) = (entry_bytes, scalar_entry_bytes)
        && simd_b > scalar_b.saturating_mul(4).saturating_add(2048)
    {
        return Ok(None);
    }
    Ok(Some(entry_id))
}

#[derive(Clone, Copy)]
struct SimdViewOnce {
    words: Value,
    element: Value,
    width: Value,
    last_x: Value,
    last_y: Value,
    row: Value,
    /// Vectorized splats reused across every `At`/`AtLinear` in the hot loop.
    width_v4: Value,
    height_v4: Value,
    last_x_v4: Value,
    last_y_v4: Value,
    last_z_v4: Value,
    last_v4: Value,
}

#[derive(Clone, Copy)]
struct SimdHoistedCtx {
    views: Value,
    width: Value,
    height: Value,
    width_v4: Value,
    height_v4: Value,
    depth_v4: Value,
    time_v4: Value,
    rate_v4: Value,
    queued_v4: Value,
    pointer_v4: [Value; 2],
    wheel_v4: [Value; 2],
    pads_v4: Value,
    window_v4: [Value; 2],
    scale_v4: Value,
    /// `[0, 1, 2, 3]` as `I32X4`.
    lane_ramp: Value,
}

struct SimdFx<'a, 'b> {
    module: &'a Module,
    safety: &'a entelechy_ir::proof::FunctionSafety,
    b: FunctionBuilder<'b>,
    ptr: types::Type,
    values: Vec<Vec<Value>>,
    types: Vec<Type>,
    args: Vec<Vec<Value>>,
    loops: Vec<(Vec<Value>, Value)>,
    ctx: Value,
    /// Scalar `(x, y, z)`, plus hoisted `y_v4_f`, `z_v4_f`, `row_base_v4`, and `x_v4`.
    coords: Option<(Value, Value, Value, Value, Value, Value, Value)>,
    vcalls: Vec<FuncRef>,
    linear: FuncRef,
    key: FuncRef,
    typed: FuncRef,
    button: FuncRef,
    half: FuncRef,
    unary4f: FuncRef,
    binary4f: FuncRef,
    settled_views: Vec<SimdViewOnce>,
    hoisted_ctx: Option<SimdHoistedCtx>,
    hoisted_params: HashMap<u32, Vec<Value>>,
    /// Active lane execution mask (`I32X4`, each lane `-1` or `0`).
    active_mask: Value,
    /// True whenever some lanes may be masked off (inside `If`/`Match`/`Loop`
    /// or inside a vectorized helper), so path-sensitive Octagon facts cannot
    /// skip hardware-trap/OOB guards on inactive lanes.
    predicated: bool,
    /// Scalar `I32` trap variable (in `entry_simd`) or `*mut u32` pointer (in `vf*`).
    trap_var: Option<Variable>,
    trap_ptr: Option<Value>,
    /// Per-lane work accounting when `module.accounted()` is true: budget,
    /// `work_v4` (`I32X4` variable in entry or `*mut [u32; 4]` in helper),
    /// and per-loop finished iteration counts (`I32X4`) keyed by loop `ValueId`.
    budget: Option<u32>,
    work_var: Option<Variable>,
    work_ptr: Option<Value>,
    ran: HashMap<u32, Value>,
    may_fail: bool,
    /// Two 16-byte stack slots for 4-lane batch math calls, plus scalar scratch.
    math_a: StackSlot,
    math_b: StackSlot,
    math_out: StackSlot,
    scratch: StackSlot,
    flags: MemFlags,
    settled: MemFlags,
    /// Stack slots holding vectorized arrays (`N * S * 16` bytes) for `Op::Subscript`.
    indexed: std::collections::HashSet<u32>,
    stored: HashMap<u32, Value>,
    /// Static stencil-offset analysis for `coord() + vec2(dx, dy)` fast-path
    /// contiguous 128-bit vector loads.
    const_f32_int: HashMap<u32, i32>,
    const_vec2_int: HashMap<u32, (i32, i32)>,
    coord_x_off: HashMap<u32, i32>,
    coord_y_off: HashMap<u32, i32>,
    coord_vec2_off: HashMap<u32, (i32, i32)>,
}

impl<'a, 'b> SimdFx<'a, 'b> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        module: &'a Module,
        safety: &'a entelechy_ir::proof::FunctionSafety,
        jit: &'a mut JITModule,
        mut b: FunctionBuilder<'b>,
        imports: &Imports,
        vfunctions: &[(FuncId, Signature)],
        ptr: types::Type,
        max_stride: usize,
    ) -> Self {
        let vcalls = vfunctions
            .iter()
            .map(|(id, _)| jit.declare_func_in_func(*id, b.func))
            .collect();
        let import = |jit: &mut JITModule, b: &mut FunctionBuilder<'b>, id: FuncId| {
            jit.declare_func_in_func(id, b.func)
        };
        let linear = import(jit, &mut b, imports.linear);
        let key = import(jit, &mut b, imports.key);
        let typed = import(jit, &mut b, imports.typed);
        let button = import(jit, &mut b, imports.button);
        let half = import(jit, &mut b, imports.half);
        let unary4f = import(jit, &mut b, imports.unary4f);
        let binary4f = import(jit, &mut b, imports.binary4f);
        let math_a =
            b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 16, 4));
        let math_b =
            b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 16, 4));
        let math_out =
            b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 16, 4));
        let scratch = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (max_stride.max(4) * 4) as u32,
            2,
        ));
        let entry_block = b.create_block();
        b.append_block_params_for_function_params(entry_block);
        b.switch_to_block(entry_block);
        b.seal_block(entry_block);
        let ctx = b.block_params(entry_block)[0];
        let neg_one = b.ins().iconst(types::I32, -1);
        let active_mask = b.ins().splat(types::I32X4, neg_one);
        Self {
            module,
            safety,
            b,
            ptr,
            values: Vec::new(),
            types: Vec::new(),
            args: Vec::new(),
            loops: Vec::new(),
            ctx,
            coords: None,
            vcalls,
            linear,
            key,
            typed,
            button,
            half,
            unary4f,
            binary4f,
            settled_views: Vec::new(),
            hoisted_ctx: None,
            hoisted_params: HashMap::new(),
            active_mask,
            predicated: false,
            trap_var: None,
            trap_ptr: None,
            budget: module.accounted().then_some(module.manifest.budget),
            work_var: None,
            work_ptr: None,
            ran: HashMap::new(),
            may_fail: false,
            math_a,
            math_b,
            math_out,
            scratch,
            flags: MemFlags::trusted(),
            settled: MemFlags::trusted().with_readonly(),
            indexed: std::collections::HashSet::new(),
            stored: HashMap::new(),
            const_f32_int: HashMap::new(),
            const_vec2_int: HashMap::new(),
            coord_x_off: HashMap::new(),
            coord_y_off: HashMap::new(),
            coord_vec2_off: HashMap::new(),
        }
    }

    fn i32c(&mut self, v: i64) -> Value {
        self.b.ins().iconst(types::I32, v)
    }

    fn f32c(&mut self, v: f32) -> Value {
        self.b.ins().f32const(v)
    }

    fn i32x4c(&mut self, v: i64) -> Value {
        let s = self.i32c(v);
        self.b.ins().splat(types::I32X4, s)
    }

    fn f32x4c(&mut self, v: f32) -> Value {
        let s = self.f32c(v);
        self.b.ins().splat(types::F32X4, s)
    }

    fn vselect(&mut self, mask_i32x4: Value, when_true: Value, when_false: Value) -> Value {
        let ty = self.b.func.dfg.value_type(when_true);
        let mask = if ty == types::F32X4 {
            self.b
                .ins()
                .bitcast(types::F32X4, MemFlags::new(), mask_i32x4)
        } else {
            mask_i32x4
        };
        self.b.ins().bitselect(mask, when_true, when_false)
    }

    fn fselect(&mut self, mask_i32x4: Value, when_true: Value, when_false: Value) -> Value {
        let fmask = self
            .b
            .ins()
            .bitcast(types::F32X4, MemFlags::new(), mask_i32x4);
        self.b.ins().bitselect(fmask, when_true, when_false)
    }

    /// Marks the speculative trap flag when any currently active lane is non-zero
    /// in `fault_mask` (`I32X4`).
    fn trap_if_mask(&mut self, fault_mask: Value) {
        self.may_fail = true;
        let active_fault = self.b.ins().band(self.active_mask, fault_mask);
        let any = self.b.ins().vany_true(active_fault);
        let any_i32 = self.b.ins().uextend(types::I32, any);
        if let Some(var) = self.trap_var {
            let cur = self.b.use_var(var);
            let next = self.b.ins().bor(cur, any_i32);
            self.b.def_var(var, next);
        } else if let Some(ptr) = self.trap_ptr {
            let cur = self.b.ins().load(types::I32, self.flags, ptr, 0);
            let next = self.b.ins().bor(cur, any_i32);
            self.b.ins().store(self.flags, next, ptr, 0);
        }
    }

    /// Marks the trap flag from a scalar boolean condition (`I8` or `I32`).
    fn trap_if_scalar(&mut self, any_i32: Value) {
        self.may_fail = true;
        if let Some(var) = self.trap_var {
            let cur = self.b.use_var(var);
            let next = self.b.ins().bor(cur, any_i32);
            self.b.def_var(var, next);
        } else if let Some(ptr) = self.trap_ptr {
            let cur = self.b.ins().load(types::I32, self.flags, ptr, 0);
            let next = self.b.ins().bor(cur, any_i32);
            self.b.ins().store(self.flags, next, ptr, 0);
        }
    }

    fn make_lane_ramp(&mut self) -> Value {
        let zero = self.i32x4c(0);
        let c1 = self.i32c(1);
        let c2 = self.i32c(2);
        let c3 = self.i32c(3);
        let v = self.b.ins().insertlane(zero, c1, 1);
        let v = self.b.ins().insertlane(v, c2, 2);
        self.b.ins().insertlane(v, c3, 3)
    }

    fn compile_helper(mut self, function: &Function) {
        let slots = function.slot_count();
        self.values = vec![Vec::new(); slots];
        self.types = vec![Type::Float; slots];
        self.indexed = collect_indexed(&function.body);
        let block = self.b.current_block().expect("entry block");
        let params: Vec<Value> = self.b.block_params(block).to_vec();
        let out = params[1];
        self.trap_ptr = Some(params[2]);
        self.work_ptr = Some(params[3]);
        self.active_mask = params[4];
        self.predicated = true;
        let mut cursor = 5;
        for arg in &function.args {
            let n = v4_types(self.module, *arg).len();
            self.args.push(params[cursor..cursor + n].to_vec());
            cursor += n;
        }
        self.block(&function.body);
        let mut offset = 0i32;
        for result in &function.results {
            for vec_val in self.values[result.0 as usize].clone() {
                self.b.ins().store(self.flags, vec_val, out, offset);
                offset += 16;
            }
        }
        self.b.ins().return_(&[]);
        self.b.finalize();
    }

    fn compile_entry(mut self, function: &Function) {
        let slots = function.slot_count();
        self.values = vec![Vec::new(); slots];
        self.types = vec![Type::Float; slots];
        self.indexed = collect_indexed(&function.body);
        let block = self.b.current_block().expect("entry block");
        let params: Vec<Value> = self.b.block_params(block).to_vec();
        let (x0, y, z, count, out0) = (params[1], params[2], params[3], params[4], params[5]);

        let trap = self.b.declare_var(types::I32);
        let zero_i32 = self.i32c(0);
        self.b.def_var(trap, zero_i32);
        self.trap_var = Some(trap);
        if self.budget.is_some() {
            let wv = self.b.declare_var(types::I32X4);
            let zv = self.i32x4c(0);
            self.b.def_var(wv, zv);
            self.work_var = Some(wv);
            self.may_fail = true;
        }

        self.settle_views(y, z);
        self.hoist_invariants(&function.body);
        let hoisted = self.hoisted_ctx.expect("hoisted ctx");

        // Precompute row-constant `y_v4_f`, `z_v4_f`, and linear `row_base_v4 = (z*h + y)*w`.
        let y_v4_i = self.b.ins().splat(types::I32X4, y);
        let z_v4_i = self.b.ins().splat(types::I32X4, z);
        let y_v4_f = self.b.ins().fcvt_from_uint(types::F32X4, y_v4_i);
        let z_v4_f = self.b.ins().fcvt_from_uint(types::F32X4, z_v4_i);
        let zh = self.b.ins().imul(z, hoisted.height);
        let row = self.b.ins().iadd(zh, y);
        let row_base = self.b.ins().imul(row, hoisted.width);
        let row_base_v4 = self.b.ins().splat(types::I32X4, row_base);

        // Process complete 4-element groups: `limit4 = count & !3`.
        let limit4 = self.b.ins().band_imm(count, !3i64);
        let out_words: usize = self
            .module
            .manifest
            .outputs
            .iter()
            .map(|p| p.ty.schema.value_words())
            .sum();
        let out_stride_bytes = (out_words * 4) as i64;
        let out_step4 = out_stride_bytes * 4;

        let header = self.b.create_block();
        let body_block = self.b.create_block();
        let exit = self.b.create_block();
        self.b.append_block_param(header, types::I32);
        self.b.append_block_param(header, self.ptr);
        self.b.append_block_param(exit, types::I32);

        self.b.ins().jump(header, &[zero_i32.into(), out0.into()]);
        self.b.switch_to_block(header);
        let header_params = self.b.block_params(header).to_vec();
        let taken = header_params[0];
        let out = header_params[1];
        let more = self.b.ins().icmp(IntCC::UnsignedLessThan, taken, limit4);
        self.b
            .ins()
            .brif(more, body_block, &[], exit, &[taken.into()]);

        self.b.switch_to_block(body_block);
        self.b.seal_block(body_block);

        let x = self.b.ins().iadd(x0, taken);
        let x_splat = self.b.ins().splat(types::I32X4, x);
        let x_v4 = self.b.ins().iadd(x_splat, hoisted.lane_ramp);
        self.coords = Some((x, y, z, x_v4, y_v4_f, z_v4_f, row_base_v4));

        // Reset active mask, trap, and per-lane work counter for this 4-element group.
        self.active_mask = self.i32x4c(-1);
        let zero_trap = self.i32c(0);
        self.b.def_var(trap, zero_trap);
        if let Some(wv) = self.work_var {
            let zv = self.i32x4c(0);
            self.b.def_var(wv, zv);
        }

        self.block(&function.body);

        let results: Vec<Value> = function
            .results
            .iter()
            .flat_map(|id| self.values[id.0 as usize].clone())
            .collect();

        // If any active lane trapped (including per-element budget exhaustion
        // or run overrun), abort BEFORE mutating `ctx.left`/`ctx.run_blocks`
        // or storing outputs so scalar replay reports the exact failing `(x, y)`.
        if self.may_fail {
            let store_block = self.b.create_block();
            let trapped = self.b.use_var(trap);
            let is_trapped = self.b.ins().icmp_imm(IntCC::NotEqual, trapped, 0);
            self.b
                .ins()
                .brif(is_trapped, exit, &[taken.into()], store_block, &[]);
            self.b.switch_to_block(store_block);
            self.b.seal_block(store_block);
        }

        // Settle the 4 lanes' accounted loop iterations into `ctx.left` /
        // `ctx.run_blocks` once the quad is known clean.
        if let Some(wv) = self.work_var {
            let work_v = self.b.use_var(wv);
            let mut sum = self.b.ins().iconst(types::I64, 0);
            for lane in 0..4u8 {
                let s = self.b.ins().extractlane(work_v, lane);
                let w64 = self.b.ins().uextend(types::I64, s);
                sum = self.b.ins().iadd(sum, w64);
            }
            let left = self
                .b
                .ins()
                .load(types::I64, self.flags, self.ctx, offsets::LEFT);
            let new_left = self.b.ins().iadd(left, sum);
            let shift = entelechy_ir::WORK_BLOCK.trailing_zeros() as i64;
            let blocks_full = self.b.ins().ushr_imm(new_left, shift);
            let rem = self
                .b
                .ins()
                .band_imm(new_left, i64::from(entelechy_ir::WORK_BLOCK - 1));
            self.b.ins().store(self.flags, rem, self.ctx, offsets::LEFT);
            let has_blocks = self.b.ins().icmp_imm(IntCC::NotEqual, blocks_full, 0);
            let hand_blk = self.b.create_block();
            let after_hand = self.b.create_block();
            self.b
                .ins()
                .brif(has_blocks, hand_blk, &[], after_hand, &[]);
            self.b.switch_to_block(hand_blk);
            self.b.seal_block(hand_blk);
            let blocks32 = self.b.ins().ireduce(types::I32, blocks_full);
            let run_blocks =
                self.b
                    .ins()
                    .load(self.ptr, self.settled, self.ctx, offsets::RUN_BLOCKS);
            let run_limit =
                self.b
                    .ins()
                    .load(types::I32, self.settled, self.ctx, offsets::RUN_LIMIT);
            let prev = self.b.ins().atomic_rmw(
                types::I32,
                MemFlags::trusted(),
                AtomicRmwOp::Add,
                run_blocks,
                blocks32,
            );
            let total = self.b.ins().iadd(prev, blocks32);
            let over = self
                .b
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, total, run_limit);
            // If the run limit just tripped, stop immediately before storing
            // so the caller's scalar replay triggers exact `Overrun`.
            self.b
                .ins()
                .brif(over, exit, &[taken.into()], after_hand, &[]);
            self.b.switch_to_block(after_hand);
            self.b.seal_block(after_hand);
        }

        // Write 4 adjacent elements to `out`.
        if results.len() == 1 {
            // Fast path for single-word outputs (e.g. Grid<Float>, Grid<Int>):
            // one 128-bit contiguous vector store writes all 4 pixels!
            self.b.ins().store(self.flags, results[0], out, 0);
        } else {
            let stride = out_stride_bytes as i32;
            for (word_idx, vec_val) in results.iter().enumerate() {
                let w_off = (word_idx * 4) as i32;
                for lane in 0..4u8 {
                    let scalar = self.b.ins().extractlane(*vec_val, lane);
                    self.b
                        .ins()
                        .store(self.flags, scalar, out, i32::from(lane) * stride + w_off);
                }
            }
        }

        let next = self.b.ins().iadd_imm(taken, 4);
        let step_out = self.b.ins().iadd_imm(out, out_step4);
        self.b.ins().jump(header, &[next.into(), step_out.into()]);
        self.b.seal_block(header);

        self.b.switch_to_block(exit);
        self.b.seal_block(exit);
        let done = self.b.block_params(exit)[0];
        self.b.ins().return_(&[done]);
        self.b.finalize();
    }

    fn settle_views(&mut self, y: Value, z: Value) {
        let views_ptr = self
            .b
            .ins()
            .load(self.ptr, self.settled, self.ctx, offsets::VIEWS);
        let inputs = self.module.manifest.inputs.len();
        let mut settled = Vec::with_capacity(inputs);
        for input in 0..inputs as u32 {
            let view = self
                .b
                .ins()
                .iadd_imm(views_ptr, offsets::VIEW_SIZE * input as i64);
            let field =
                |fx: &mut Self, offset: i32| fx.b.ins().load(types::I32, fx.settled, view, offset);
            let words = self
                .b
                .ins()
                .load(self.ptr, self.settled, view, offsets::VIEW_WORDS);
            let width = field(self, offsets::VIEW_WIDTH);
            let height = field(self, offsets::VIEW_HEIGHT);
            let depth = field(self, offsets::VIEW_DEPTH);
            let element = field(self, offsets::VIEW_BYTES);
            let last_x = self.b.ins().iadd_imm(width, -1);
            let last_y = self.b.ins().iadd_imm(height, -1);
            let last_z = self.b.ins().iadd_imm(depth, -1);
            let cy = self.b.ins().umin(y, last_y);
            let cz = self.b.ins().umin(z, last_z);
            let layer = self.b.ins().imul(cz, height);
            let row = self.b.ins().iadd(layer, cy);
            let row = self.b.ins().imul(row, width);
            let rows = self.b.ins().imul(width, height);
            let count = self.b.ins().imul(rows, depth);
            let last = self.b.ins().iadd_imm(count, -1);
            let width_v4 = self.b.ins().splat(types::I32X4, width);
            let height_v4 = self.b.ins().splat(types::I32X4, height);
            let last_x_v4 = self.b.ins().splat(types::I32X4, last_x);
            let last_y_v4 = self.b.ins().splat(types::I32X4, last_y);
            let last_z_v4 = self.b.ins().splat(types::I32X4, last_z);
            let last_v4 = self.b.ins().splat(types::I32X4, last);
            settled.push(SimdViewOnce {
                words,
                element,
                width,
                last_x,
                last_y,
                row,
                width_v4,
                height_v4,
                last_x_v4,
                last_y_v4,
                last_z_v4,
                last_v4,
            });
        }
        self.settled_views = settled;
    }

    fn hoist_invariants(&mut self, body: &[Instruction]) {
        fn collect_params(body: &[Instruction], used: &mut Vec<(u32, Type)>) {
            for inst in body {
                if let Op::Param(index) = inst.op
                    && !used.iter().any(|(i, _)| *i == index)
                {
                    used.push((index, inst.ty));
                }
                inst.op
                    .for_each_block(|block| collect_params(&block.body, used));
            }
        }
        let views = self
            .b
            .ins()
            .load(self.ptr, self.settled, self.ctx, offsets::VIEWS);
        let width = self
            .b
            .ins()
            .load(types::I32, self.settled, self.ctx, offsets::WIDTH);
        let height = self
            .b
            .ins()
            .load(types::I32, self.settled, self.ctx, offsets::HEIGHT);
        let depth = self
            .b
            .ins()
            .load(types::I32, self.settled, self.ctx, offsets::DEPTH);
        let time = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::TIME);
        let rate = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::RATE);
        let queued = self
            .b
            .ins()
            .load(types::I32, self.settled, self.ctx, offsets::QUEUED);
        let px = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::POINTER);
        let py = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::POINTER + 4);
        let wx = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::WHEEL);
        let wy = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::WHEEL + 4);
        let pads = self
            .b
            .ins()
            .load(types::I32, self.settled, self.ctx, offsets::PADS);
        let winx = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::WINDOW);
        let winy = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::WINDOW + 4);
        let scale = self
            .b
            .ins()
            .load(types::F32, self.settled, self.ctx, offsets::SCALE);
        let lane_ramp = self.make_lane_ramp();
        self.hoisted_ctx = Some(SimdHoistedCtx {
            views,
            width,
            height,
            width_v4: self.b.ins().splat(types::I32X4, width),
            height_v4: self.b.ins().splat(types::I32X4, height),
            depth_v4: self.b.ins().splat(types::I32X4, depth),
            time_v4: self.b.ins().splat(types::F32X4, time),
            rate_v4: self.b.ins().splat(types::F32X4, rate),
            queued_v4: self.b.ins().splat(types::I32X4, queued),
            pointer_v4: [
                self.b.ins().splat(types::F32X4, px),
                self.b.ins().splat(types::F32X4, py),
            ],
            wheel_v4: [
                self.b.ins().splat(types::F32X4, wx),
                self.b.ins().splat(types::F32X4, wy),
            ],
            pads_v4: self.b.ins().splat(types::I32X4, pads),
            window_v4: [
                self.b.ins().splat(types::F32X4, winx),
                self.b.ins().splat(types::F32X4, winy),
            ],
            scale_v4: self.b.ins().splat(types::F32X4, scale),
            lane_ramp,
        });

        let mut used_params = Vec::new();
        collect_params(body, &mut used_params);
        if used_params.is_empty() {
            return;
        }
        let base = self
            .b
            .ins()
            .load(self.ptr, self.settled, self.ctx, offsets::PARAMS);
        for (index, ty) in used_params {
            let tys = word_types(self.module, ty);
            if tys.len() > 16 {
                continue;
            }
            let offset: usize = self.module.manifest.params[..index as usize]
                .iter()
                .map(|p| byte_size(&word_types(self.module, p.ty)) as usize)
                .sum();
            let mut vals = Vec::with_capacity(tys.len());
            for (k, &t) in tys.iter().enumerate() {
                let s = self
                    .b
                    .ins()
                    .load(t, self.settled, base, (offset + k * 4) as i32);
                vals.push(self.b.ins().splat(v4_type(t), s));
            }
            self.hoisted_params.insert(index, vals);
        }
    }

    fn words(&self, id: &entelechy_ir::ValueId) -> Vec<Value> {
        self.values[id.0 as usize].clone()
    }

    fn ty(&self, id: &entelechy_ir::ValueId) -> Type {
        self.types[id.0 as usize]
    }

    fn block(&mut self, instructions: &[Instruction]) {
        for instruction in instructions {
            self.types[instruction.id.0 as usize] = instruction.ty;
            self.note_stencil_offset(instruction);
            let words = self.instruction(instruction);
            self.values[instruction.id.0 as usize] = words;
            let id = instruction.id.0;
            if self.indexed.contains(&id) && !self.stored.contains_key(&id) {
                let addr = self.store_v4_array(instruction.id);
                self.stored.insert(id, addr);
            }
        }
    }

    /// Tracks compile-time integer `(dx, dy)` offsets from `Op::Coord` so 2D
    /// stencil `Op::At(grid, coord() ± (dx, dy))` reads lower to one 128-bit
    /// contiguous vector load instead of 4-way gather + floor/clamp.
    fn note_stencil_offset(&mut self, inst: &Instruction) {
        if self.coords.is_none() {
            return;
        }
        let id = inst.id.0;
        match &inst.op {
            Op::Coord if inst.ty == Type::Vec2 => {
                self.coord_vec2_off.insert(id, (0, 0));
            }
            Op::Const(entelechy_ir::Value::Float(v)) => {
                if let Some(n) = exact_small_int_f32(*v) {
                    self.const_f32_int.insert(id, n);
                }
            }
            Op::Const(entelechy_ir::Value::Vec2([dx, dy])) => {
                if let (Some(ix), Some(iy)) = (exact_small_int_f32(*dx), exact_small_int_f32(*dy)) {
                    self.const_vec2_int.insert(id, (ix, iy));
                }
            }
            Op::Extract(src, 0) => {
                if let Some(&(dx, _)) = self.coord_vec2_off.get(&src.0) {
                    self.coord_x_off.insert(id, dx);
                }
            }
            Op::Extract(src, 1) => {
                if let Some(&(_, dy)) = self.coord_vec2_off.get(&src.0) {
                    self.coord_y_off.insert(id, dy);
                }
            }
            Op::Construct(parts) if inst.ty == Type::Vec2 && parts.len() == 2 => {
                if let (Some(&dx), Some(&dy)) = (
                    self.const_f32_int.get(&parts[0].0),
                    self.const_f32_int.get(&parts[1].0),
                ) {
                    self.const_vec2_int.insert(id, (dx, dy));
                } else if let (Some(&dx), Some(&dy)) = (
                    self.coord_x_off.get(&parts[0].0),
                    self.coord_y_off.get(&parts[1].0),
                ) {
                    self.coord_vec2_off.insert(id, (dx, dy));
                }
            }
            Op::Binary(BinaryOp::Add, a, b) => {
                if let (Some(&(cx, cy)), Some(&(dx, dy))) =
                    (self.coord_vec2_off.get(&a.0), self.const_vec2_int.get(&b.0))
                {
                    self.coord_vec2_off.insert(id, (cx + dx, cy + dy));
                } else if let (Some(&(dx, dy)), Some(&(cx, cy))) =
                    (self.const_vec2_int.get(&a.0), self.coord_vec2_off.get(&b.0))
                {
                    self.coord_vec2_off.insert(id, (cx + dx, cy + dy));
                } else if let (Some(&cx), Some(&dx)) =
                    (self.coord_x_off.get(&a.0), self.const_f32_int.get(&b.0))
                {
                    self.coord_x_off.insert(id, cx + dx);
                } else if let (Some(&cy), Some(&dy)) =
                    (self.coord_y_off.get(&a.0), self.const_f32_int.get(&b.0))
                {
                    self.coord_y_off.insert(id, cy + dy);
                }
            }
            Op::Binary(BinaryOp::Sub, a, b) => {
                if let (Some(&(cx, cy)), Some(&(dx, dy))) =
                    (self.coord_vec2_off.get(&a.0), self.const_vec2_int.get(&b.0))
                {
                    self.coord_vec2_off.insert(id, (cx - dx, cy - dy));
                } else if let (Some(&cx), Some(&dx)) =
                    (self.coord_x_off.get(&a.0), self.const_f32_int.get(&b.0))
                {
                    self.coord_x_off.insert(id, cx - dx);
                } else if let (Some(&cy), Some(&dy)) =
                    (self.coord_y_off.get(&a.0), self.const_f32_int.get(&b.0))
                {
                    self.coord_y_off.insert(id, cy - dy);
                }
            }
            _ => {}
        }
    }

    /// Fast path for 2D stencil `Op::At(input, coord() + (dx, dy))` on wide
    /// 1..=2 word grids: collapses floor/clamp/4-way gather into a single
    /// 128-bit contiguous load (1-word) or fixed-offset loads (2-word) for
    /// interior pixels, falling back to exact gather only on the 1-quad border.
    fn try_stencil_at(
        &mut self,
        input: u32,
        address: &entelechy_ir::ValueId,
        tys: &[types::Type],
    ) -> Option<Vec<Value>> {
        let &(dx, dy) = self.coord_vec2_off.get(&address.0)?;
        let (x, y, _, _, _, _, _) = self.coords?;
        let view = *self.settled_views.get(input as usize)?;
        let wide = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .is_wide();
        if !wide || tys.is_empty() || tys.len() > 2 {
            return None;
        }
        // Check `x + dx >= 0 && x + dx + 3 <= last_x` (all 4 horizontal lanes
        // lie strictly inside `[0, width - 1]` with unit stride!).
        let x_start = if dx == 0 {
            x
        } else {
            self.b.ins().iadd_imm(x, i64::from(dx))
        };
        let x_end = self.b.ins().iadd_imm(x_start, 3);
        let ge0 = self
            .b
            .ins()
            .icmp_imm(IntCC::SignedGreaterThanOrEqual, x_start, 0);
        let le_last = self
            .b
            .ins()
            .icmp(IntCC::SignedLessThanOrEqual, x_end, view.last_x);
        let in_row = self.b.ins().band(ge0, le_last);

        let fast_blk = self.b.create_block();
        let slow_blk = self.b.create_block();
        let join_blk = self.b.create_block();
        let vtys: Vec<types::Type> = tys.iter().map(|&t| v4_type(t)).collect();
        for &vt in &vtys {
            self.b.append_block_param(join_blk, vt);
        }
        self.b.ins().brif(in_row, fast_blk, &[], slow_blk, &[]);

        self.b.switch_to_block(fast_blk);
        self.b.seal_block(fast_blk);
        let y_off = if dy == 0 {
            y
        } else {
            self.b.ins().iadd_imm(y, i64::from(dy))
        };
        let zero = self.i32c(0);
        let y_lo = self.b.ins().smax(y_off, zero);
        let cy = self.b.ins().smin(y_lo, view.last_y);
        let row_start = self.b.ins().imul(cy, view.width);
        let idx0 = self.b.ins().iadd(row_start, x_start);
        let elem_bytes = (tys.len() * 4) as i64;
        let off_b = self.b.ins().imul_imm(idx0, elem_bytes);
        let off = self.b.ins().uextend(self.ptr, off_b);
        let addr = self.b.ins().iadd(view.words, off);
        let fast_args: Vec<BlockArg> = if tys.len() == 1 {
            let v = self.b.ins().load(vtys[0], self.settled, addr, 0);
            vec![v.into()]
        } else {
            let mut v0 = self.zero_vec_for(vtys[0]);
            let mut v1 = self.zero_vec_for(vtys[1]);
            for lane in 0..4u8 {
                let l_off = i32::from(lane) * 8;
                let s0 = self.b.ins().load(tys[0], self.settled, addr, l_off);
                let s1 = self.b.ins().load(tys[1], self.settled, addr, l_off + 4);
                v0 = self.b.ins().insertlane(v0, s0, lane);
                v1 = self.b.ins().insertlane(v1, s1, lane);
            }
            vec![v0.into(), v1.into()]
        };
        self.b.ins().jump(join_blk, &fast_args);

        self.b.switch_to_block(slow_blk);
        self.b.seal_block(slow_blk);
        let idx_v4 = self.address_index_v4(input, address);
        let slow_args: Vec<BlockArg> = self
            .gather_elements(input, idx_v4, None, tys)
            .into_iter()
            .map(Into::into)
            .collect();
        self.b.ins().jump(join_blk, &slow_args);

        self.b.switch_to_block(join_blk);
        self.b.seal_block(join_blk);
        Some(self.b.block_params(join_blk).to_vec())
    }

    /// Stores each `F32X4`/`I32X4` word of `id` into a 16-byte-aligned stack
    /// slot so `Op::Subscript` can index any lane in O(1).
    fn store_v4_array(&mut self, id: entelechy_ir::ValueId) -> Value {
        let vecs = self.words(&id);
        let bytes = (vecs.len() * 16).max(16) as u32;
        let slot = self.b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            bytes,
            4,
        ));
        for (k, v) in vecs.iter().enumerate() {
            self.b.ins().stack_store(*v, slot, (k * 16) as i32);
        }
        self.b.ins().stack_addr(self.ptr, slot, 0)
    }

    fn view_ptr(&mut self, input: u32) -> Value {
        let views = match self.hoisted_ctx {
            Some(c) => c.views,
            None => self
                .b
                .ins()
                .load(self.ptr, self.settled, self.ctx, offsets::VIEWS),
        };
        self.b
            .ins()
            .iadd_imm(views, offsets::VIEW_SIZE * input as i64)
    }

    fn load_scalar_elem(&mut self, input: u32, base: Value, tys: &[types::Type]) -> Vec<Value> {
        let encoding = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .uniform_encoding()
            .unwrap_or(Encoding::Word);
        if encoding == Encoding::Word {
            tys.iter()
                .enumerate()
                .map(|(k, &t)| self.b.ins().load(t, self.settled, base, (k * 4) as i32))
                .collect()
        } else {
            let unit = encoding.bytes() as i32;
            (0..tys.len())
                .map(|k| self.narrow_load(encoding, base, k as i32 * unit))
                .collect()
        }
    }

    fn narrow_load(&mut self, encoding: Encoding, base: Value, offset: i32) -> Value {
        let (i, f, flags) = (types::I32, types::F32, self.settled);
        let unit = |fx: &mut Self, raw: Value, signed: bool, scale: f32| {
            let x = if signed {
                fx.b.ins().fcvt_from_sint(f, raw)
            } else {
                fx.b.ins().fcvt_from_uint(f, raw)
            };
            let scale = fx.f32c(scale);
            fx.b.ins().fmul(x, scale)
        };
        match encoding {
            Encoding::U8 => self.b.ins().uload8(i, flags, base, offset),
            Encoding::I8 => self.b.ins().sload8(i, flags, base, offset),
            Encoding::U16 => self.b.ins().uload16(i, flags, base, offset),
            Encoding::I16 => self.b.ins().sload16(i, flags, base, offset),
            Encoding::Unorm8 => {
                let raw = self.b.ins().uload8(i, flags, base, offset);
                unit(self, raw, false, encoding::UNORM8)
            }
            Encoding::Unorm16 => {
                let raw = self.b.ins().uload16(i, flags, base, offset);
                unit(self, raw, false, encoding::UNORM16)
            }
            Encoding::Snorm8 => {
                let raw = self.b.ins().sload8(i, flags, base, offset);
                let x = unit(self, raw, true, encoding::SNORM8);
                let floor = self.f32c(-1.0);
                self.b.ins().fmax(x, floor)
            }
            Encoding::F16 => {
                let raw = self.b.ins().uload16(i, flags, base, offset);
                let call = self.b.ins().call(self.half, &[raw]);
                let bits = self.b.inst_results(call)[0];
                self.b.ins().bitcast(f, MemFlags::new(), bits)
            }
            Encoding::Word => self.b.ins().load(i, flags, base, offset),
        }
    }

    /// Gathers 4 elements at `idx_v4: I32X4` (+ optional per-lane `within_v4`
    /// byte offset) into `tys.len()` SIMD registers (`F32X4`/`I32X4`).
    fn gather_elements(
        &mut self,
        input: u32,
        idx_v4: Value,
        within_v4: Option<Value>,
        tys: &[types::Type],
    ) -> Vec<Value> {
        let (words, element) = if let Some(v) = self.settled_views.get(input as usize).copied() {
            (v.words, v.element)
        } else {
            let view = self.view_ptr(input);
            let words = self
                .b
                .ins()
                .load(self.ptr, self.settled, view, offsets::VIEW_WORDS);
            let bytes = self
                .b
                .ins()
                .load(types::I32, self.settled, view, offsets::VIEW_BYTES);
            (words, bytes)
        };
        let mut out_vecs: Vec<Value> = tys
            .iter()
            .map(|&t| {
                if t == types::F32 {
                    self.f32x4c(0.0)
                } else {
                    self.i32x4c(0)
                }
            })
            .collect();
        for lane in 0..4u8 {
            let idx = self.b.ins().extractlane(idx_v4, lane);
            let mut bytes = self.b.ins().imul(idx, element);
            if let Some(w_v4) = within_v4 {
                let w = self.b.ins().extractlane(w_v4, lane);
                bytes = self.b.ins().iadd(bytes, w);
            }
            let off = self.b.ins().uextend(self.ptr, bytes);
            let addr = self.b.ins().iadd(words, off);
            let vals = self.load_scalar_elem(input, addr, tys);
            for (slot, val) in out_vecs.iter_mut().zip(vals) {
                *slot = self.b.ins().insertlane(*slot, val, lane);
            }
        }
        out_vecs
    }

    fn clamp_axis_v4(&mut self, v: Value, last_v4: Value) -> Value {
        let zero = self.f32x4c(0.0);
        let nan = self.b.ins().fcmp(FloatCC::Unordered, v, v);
        let clean = self.fselect(nan, zero, v);
        let fl = self.b.ins().floor(clean);
        let whole = self.b.ins().fcvt_to_uint_sat(types::I32X4, fl);
        self.b.ins().umin(whole, last_v4)
    }

    fn float_index_v4(&mut self, input: u32, x: Value, y: Value, z: Value) -> Value {
        let (width_v4, height_v4, last_x_v4, last_y_v4, last_z_v4) =
            if let Some(v) = self.settled_views.get(input as usize).copied() {
                (
                    v.width_v4,
                    v.height_v4,
                    v.last_x_v4,
                    v.last_y_v4,
                    v.last_z_v4,
                )
            } else {
                let view = self.view_ptr(input);
                let w = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_WIDTH);
                let h = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_HEIGHT);
                let d = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_DEPTH);
                let lx = self.b.ins().iadd_imm(w, -1);
                let ly = self.b.ins().iadd_imm(h, -1);
                let lz = self.b.ins().iadd_imm(d, -1);
                (
                    self.b.ins().splat(types::I32X4, w),
                    self.b.ins().splat(types::I32X4, h),
                    self.b.ins().splat(types::I32X4, lx),
                    self.b.ins().splat(types::I32X4, ly),
                    self.b.ins().splat(types::I32X4, lz),
                )
            };
        let cx = self.clamp_axis_v4(x, last_x_v4);
        let cy = self.clamp_axis_v4(y, last_y_v4);
        let cz = self.clamp_axis_v4(z, last_z_v4);
        let layer = self.b.ins().imul(cz, height_v4);
        let row = self.b.ins().iadd(layer, cy);
        let scaled = self.b.ins().imul(row, width_v4);
        self.b.ins().iadd(scaled, cx)
    }

    fn rows_index_v4(&mut self, input: u32, addr_v4: Value) -> Value {
        let last_v4 = if let Some(v) = self.settled_views.get(input as usize).copied() {
            v.last_v4
        } else {
            let view = self.view_ptr(input);
            let w = self
                .b
                .ins()
                .load(types::I32, self.settled, view, offsets::VIEW_WIDTH);
            let h = self
                .b
                .ins()
                .load(types::I32, self.settled, view, offsets::VIEW_HEIGHT);
            let d = self
                .b
                .ins()
                .load(types::I32, self.settled, view, offsets::VIEW_DEPTH);
            let wh = self.b.ins().imul(w, h);
            let count = self.b.ins().imul(wh, d);
            let last = self.b.ins().iadd_imm(count, -1);
            self.b.ins().splat(types::I32X4, last)
        };
        let zero = self.i32x4c(0);
        let lo = self.b.ins().smax(addr_v4, zero);
        self.b.ins().smin(lo, last_v4)
    }

    fn address_index_v4(&mut self, input: u32, address: &entelechy_ir::ValueId) -> Value {
        let words = self.words(address);
        match self.ty(address) {
            Type::Int => self.rows_index_v4(input, words[0]),
            Type::Vec2 => {
                let zero = self.f32x4c(0.0);
                self.float_index_v4(input, words[0], words[1], zero)
            }
            _ => self.float_index_v4(input, words[0], words[1], words[2]),
        }
    }

    fn linear_axis_v4(&mut self, value: Value, last_v4: Value) -> (Value, Value, Value) {
        let zero = self.f32x4c(0.0);
        let half = self.f32x4c(0.5);
        let one = self.f32x4c(1.0);
        let nan = self.b.ins().fcmp(FloatCC::Unordered, value, value);
        let sub = self.b.ins().fsub(value, half);
        let t = self.fselect(nan, zero, sub);
        let fl = self.b.ins().floor(t);
        let whole = self.b.ins().fcvt_to_uint_sat(types::I32X4, fl);
        let lower = self.b.ins().umin(whole, last_v4);
        let below = self.b.ins().icmp(IntCC::UnsignedLessThan, lower, last_v4);
        let step = self.b.ins().ushr_imm(below, 31);
        let upper = self.b.ins().iadd(lower, step);
        let diff = self.b.ins().fsub(t, fl);
        let lt0 = self.b.ins().fcmp(FloatCC::LessThan, diff, zero);
        let c0 = self.fselect(lt0, zero, diff);
        let gt1 = self.b.ins().fcmp(FloatCC::GreaterThan, c0, one);
        let c1 = self.fselect(gt1, one, c0);
        let neg = self.b.ins().fcmp(FloatCC::LessThan, t, zero);
        let weight = self.fselect(neg, zero, c1);
        (lower, upper, weight)
    }

    fn linear_words_v4(
        &mut self,
        input: u32,
        position: &entelechy_ir::ValueId,
        tys: &[types::Type],
    ) -> Vec<Value> {
        let pos = self.words(position);
        let pos_ty = self.ty(position);
        let (width_v4, height_v4, last_x_v4, last_y_v4, last_z_v4) =
            if let Some(v) = self.settled_views.get(input as usize).copied() {
                (
                    v.width_v4,
                    v.height_v4,
                    v.last_x_v4,
                    v.last_y_v4,
                    v.last_z_v4,
                )
            } else {
                let view = self.view_ptr(input);
                let w = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_WIDTH);
                let h = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_HEIGHT);
                let d = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_DEPTH);
                let lx = self.b.ins().iadd_imm(w, -1);
                let ly = self.b.ins().iadd_imm(h, -1);
                let lz = self.b.ins().iadd_imm(d, -1);
                (
                    self.b.ins().splat(types::I32X4, w),
                    self.b.ins().splat(types::I32X4, h),
                    self.b.ins().splat(types::I32X4, lx),
                    self.b.ins().splat(types::I32X4, ly),
                    self.b.ins().splat(types::I32X4, lz),
                )
            };
        let zero = self.f32x4c(0.0);
        let one = self.f32x4c(1.0);
        let (x0, x1, fx) = self.linear_axis_v4(pos[0], last_x_v4);
        let xw0 = self.b.ins().fsub(one, fx);
        let corners: Vec<(Value, Value)> = match pos_ty {
            Type::Float => vec![(x0, xw0), (x1, fx)],
            Type::Vec2 => {
                let (y0, y1, fy) = self.linear_axis_v4(pos[1], last_y_v4);
                let yw0 = self.b.ins().fsub(one, fy);
                let r0 = self.b.ins().imul(y0, width_v4);
                let r1 = self.b.ins().imul(y1, width_v4);
                vec![
                    (self.b.ins().iadd(r0, x0), self.b.ins().fmul(xw0, yw0)),
                    (self.b.ins().iadd(r0, x1), self.b.ins().fmul(fx, yw0)),
                    (self.b.ins().iadd(r1, x0), self.b.ins().fmul(xw0, fy)),
                    (self.b.ins().iadd(r1, x1), self.b.ins().fmul(fx, fy)),
                ]
            }
            _ => {
                let (y0, y1, fy) = self.linear_axis_v4(pos[1], last_y_v4);
                let (z0, z1, fz) = self.linear_axis_v4(pos[2], last_z_v4);
                let yw0 = self.b.ins().fsub(one, fy);
                let zw0 = self.b.ins().fsub(one, fz);
                let wh = self.b.ins().imul(width_v4, height_v4);
                let l0 = self.b.ins().imul(z0, wh);
                let l1 = self.b.ins().imul(z1, wh);
                let r0 = self.b.ins().imul(y0, width_v4);
                let r1 = self.b.ins().imul(y1, width_v4);
                let w00 = self.b.ins().fmul(xw0, yw0);
                let w10 = self.b.ins().fmul(fx, yw0);
                let w01 = self.b.ins().fmul(xw0, fy);
                let w11 = self.b.ins().fmul(fx, fy);
                let mut out = Vec::with_capacity(8);
                for (l, zw) in [(l0, zw0), (l1, fz)] {
                    let lr0 = self.b.ins().iadd(l, r0);
                    let lr1 = self.b.ins().iadd(l, r1);
                    out.push((self.b.ins().iadd(lr0, x0), self.b.ins().fmul(w00, zw)));
                    out.push((self.b.ins().iadd(lr0, x1), self.b.ins().fmul(w10, zw)));
                    out.push((self.b.ins().iadd(lr1, x0), self.b.ins().fmul(w01, zw)));
                    out.push((self.b.ins().iadd(lr1, x1), self.b.ins().fmul(w11, zw)));
                }
                out
            }
        };
        let mut sums = vec![zero; tys.len()];
        for (idx_v4, weight) in corners {
            let vals = self.gather_elements(input, idx_v4, None, tys);
            let active = self.b.ins().fcmp(FloatCC::NotEqual, weight, zero);
            for (sum, val) in sums.iter_mut().zip(vals) {
                let prod = self.b.ins().fmul(val, weight);
                let added = self.b.ins().fadd(*sum, prod);
                *sum = self.fselect(active, added, *sum);
            }
        }
        sums
    }

    fn part_offset_v4(
        &mut self,
        input: u32,
        path: &[entelechy_ir::Step],
        words: usize,
        unit: i64,
    ) -> Value {
        let element = self.module.manifest.inputs[input as usize].element();
        let layout = entelechy_ir::part_layout(&self.module.structs, element, path)
            .expect("a path validation walked");
        let mut offset = self.i32x4c(layout.base as i64);
        let zero = self.i32x4c(0);
        for (index, count, stride) in layout.steps {
            let at = self.words(&index)[0];
            let last = self.i32x4c(count as i64 - 1);
            let floored = self.b.ins().smax(at, zero);
            let clamped = self.b.ins().smin(floored, last);
            let stride_v = self.i32x4c(stride as i64);
            let scaled = self.b.ins().imul(clamped, stride_v);
            offset = self.b.ins().iadd(offset, scaled);
        }
        let stride = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();
        let last = self.i32x4c(stride.saturating_sub(words) as i64);
        let held = self.b.ins().smin(offset, last);
        let inside = self.b.ins().smax(held, zero);
        let unit_v = self.i32x4c(unit);
        self.b.ins().imul(inside, unit_v)
    }

    fn fmin_v4(&mut self, a: Value, b: Value) -> Value {
        let m = self.b.ins().fmin(a, b);
        self.nan_gives_way_v4(a, b, m)
    }

    fn fmax_v4(&mut self, a: Value, b: Value) -> Value {
        let m = self.b.ins().fmax(a, b);
        self.nan_gives_way_v4(a, b, m)
    }

    fn nan_gives_way_v4(&mut self, a: Value, b: Value, m: Value) -> Value {
        let b_nan = self.b.ins().fcmp(FloatCC::Unordered, b, b);
        let m = self.fselect(b_nan, a, m);
        let a_nan = self.b.ins().fcmp(FloatCC::Unordered, a, a);
        self.fselect(a_nan, b, m)
    }

    fn unary_math4(&mut self, tag: i64, v: Value) -> Value {
        let in_ptr = self.b.ins().stack_addr(self.ptr, self.math_a, 0);
        let out_ptr = self.b.ins().stack_addr(self.ptr, self.math_out, 0);
        self.b.ins().stack_store(v, self.math_a, 0);
        let tag_v = self.i32c(tag);
        self.b.ins().call(self.unary4f, &[tag_v, in_ptr, out_ptr]);
        self.b.ins().stack_load(types::F32X4, self.math_out, 0)
    }

    fn binary_math4(&mut self, tag: i64, a: Value, b: Value) -> Value {
        let a_ptr = self.b.ins().stack_addr(self.ptr, self.math_a, 0);
        let b_ptr = self.b.ins().stack_addr(self.ptr, self.math_b, 0);
        let out_ptr = self.b.ins().stack_addr(self.ptr, self.math_out, 0);
        self.b.ins().stack_store(a, self.math_a, 0);
        self.b.ins().stack_store(b, self.math_b, 0);
        let tag_v = self.i32c(tag);
        self.b
            .ins()
            .call(self.binary4f, &[tag_v, a_ptr, b_ptr, out_ptr]);
        self.b.ins().stack_load(types::F32X4, self.math_out, 0)
    }

    fn zip2(
        &mut self,
        a: &[Value],
        b: &[Value],
        mut f: impl FnMut(&mut Self, Value, Value) -> Value,
    ) -> Vec<Value> {
        let n = a.len().max(b.len());
        (0..n)
            .map(|k| {
                let x = if a.len() == 1 { a[0] } else { a[k] };
                let y = if b.len() == 1 { b[0] } else { b[k] };
                f(self, x, y)
            })
            .collect()
    }

    fn zip3(
        &mut self,
        a: &[Value],
        b: &[Value],
        c: &[Value],
        mut f: impl FnMut(&mut Self, Value, Value, Value) -> Value,
    ) -> Vec<Value> {
        let n = a.len().max(b.len()).max(c.len());
        (0..n)
            .map(|k| {
                let x = if a.len() == 1 { a[0] } else { a[k] };
                let y = if b.len() == 1 { b[0] } else { b[k] };
                let z = if c.len() == 1 { c[0] } else { c[k] };
                f(self, x, y, z)
            })
            .collect()
    }

    fn zero_vec_for(&mut self, t: types::Type) -> Value {
        if t == types::F32X4 {
            self.f32x4c(0.0)
        } else {
            self.i32x4c(0)
        }
    }

    fn instruction(&mut self, instruction: &Instruction) -> Vec<Value> {
        let ty = instruction.ty;
        let id = instruction.id;
        match &instruction.op {
            Op::Const(value) => value
                .numbers()
                .into_iter()
                .map(|number| match number {
                    entelechy_ir::Number::Float(v) => self.f32x4c(v),
                    entelechy_ir::Number::Int(v) => self.i32x4c(i64::from(v)),
                    entelechy_ir::Number::Bool(v) => self.i32x4c(i64::from(v)),
                    _ => unreachable!("filtered by can_vectorize"),
                })
                .collect(),
            Op::Param(index) => {
                if let Some(vals) = self.hoisted_params.get(index) {
                    return vals.clone();
                }
                let offset: usize = self.module.manifest.params[..*index as usize]
                    .iter()
                    .map(|p| byte_size(&word_types(self.module, p.ty)) as usize)
                    .sum();
                let base = self
                    .b
                    .ins()
                    .load(self.ptr, self.settled, self.ctx, offsets::PARAMS);
                let tys = word_types(self.module, ty);
                tys.iter()
                    .enumerate()
                    .map(|(k, &t)| {
                        let s = self
                            .b
                            .ins()
                            .load(t, self.settled, base, (offset + k * 4) as i32);
                        self.b.ins().splat(v4_type(t), s)
                    })
                    .collect()
            }
            Op::Arg(index) => self.args[*index as usize].clone(),
            Op::Unary(UnaryOp::Neg, a) => {
                let words = self.words(a);
                if self.ty(a).is_int_kind() {
                    let zero = self.i32x4c(0);
                    let min_i = self.i32x4c(i64::from(i32::MIN));
                    words
                        .iter()
                        .map(|&w| {
                            let ov = self.b.ins().icmp(IntCC::Equal, w, min_i);
                            self.trap_if_mask(ov);
                            self.b.ins().isub(zero, w)
                        })
                        .collect()
                } else {
                    words.iter().map(|&w| self.b.ins().fneg(w)).collect()
                }
            }
            Op::Unary(UnaryOp::Not, a) => {
                let v = self.words(a)[0];
                let zero = self.i32x4c(0);
                let eq = self.b.ins().icmp(IntCC::Equal, v, zero);
                vec![self.b.ins().ushr_imm(eq, 31)]
            }
            Op::Binary(op, a, b) => self.binary(id, *op, a, b),
            Op::Construct(parts) => {
                if ty.components().is_none() {
                    parts.iter().flat_map(|part| self.words(part)).collect()
                } else {
                    parts
                        .iter()
                        .map(|part| {
                            let w = self.words(part)[0];
                            match self.ty(part) {
                                Type::Int | Type::Bool => {
                                    self.b.ins().fcvt_from_sint(types::F32X4, w)
                                }
                                _ => w,
                            }
                        })
                        .collect()
                }
            }
            Op::Extract(source, component) => {
                let words = self.words(source);
                match self.ty(source) {
                    Type::Struct(index) => {
                        let start = field_offset(self.module, index, *component as usize);
                        let n = word_types(self.module, ty).len();
                        words[start..start + n].to_vec()
                    }
                    other if other.order().is_some() => {
                        let n = usize::from(other.order().unwrap_or(1));
                        let start = *component as usize * n;
                        words[start..start + n].to_vec()
                    }
                    _ => vec![words[*component as usize]],
                }
            }
            Op::Subscript(array, index) => {
                let count = match self.ty(array) {
                    Type::Struct(struct_index) => {
                        self.module.structs[struct_index as usize].fields.len()
                    }
                    other => other
                        .order()
                        .or(other.lanes().map(|(n, _)| n))
                        .map_or(1, usize::from),
                };
                let base = if let Some(&addr) = self.stored.get(&array.0) {
                    addr
                } else {
                    let addr = self.store_v4_array(*array);
                    self.stored.insert(array.0, addr);
                    addr
                };
                let raw = self.words(index)[0];
                let clamped = if !self.predicated && self.safety.in_bounds_subscript.contains(&id) {
                    raw
                } else {
                    let zero = self.i32x4c(0);
                    let last = self.i32x4c(count as i64 - 1);
                    let lo = self.b.ins().smax(raw, zero);
                    self.b.ins().smin(lo, last)
                };
                let tys = word_types(self.module, ty);
                let elem_words = tys.len() as i64;
                let mut out_vecs: Vec<Value> =
                    tys.iter().map(|&t| self.zero_vec_for(v4_type(t))).collect();
                for lane in 0..4u8 {
                    let idx = self.b.ins().extractlane(clamped, lane);
                    let scaled = self.b.ins().imul_imm(idx, elem_words * 16);
                    let off = self.b.ins().uextend(self.ptr, scaled);
                    let elem_base = self.b.ins().iadd(base, off);
                    for (k, (&t, slot)) in tys.iter().zip(out_vecs.iter_mut()).enumerate() {
                        let byte_off = (k * 16 + usize::from(lane) * 4) as i32;
                        let val = self.b.ins().load(t, self.flags, elem_base, byte_off);
                        *slot = self.b.ins().insertlane(*slot, val, lane);
                    }
                }
                out_vecs
            }
            Op::Call(callee, args) => {
                self.may_fail = true;
                let res_tys = v4_types(self.module, ty);
                let slot = self.b.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    (res_tys.len() * 16).max(16) as u32,
                    4,
                ));
                let out = self.b.ins().stack_addr(self.ptr, slot, 0);
                // Pass a trap pointer; if inside `entry_simd`, sync through a tiny stack word.
                let (trap_ptr, trap_slot) = if let Some(ptr) = self.trap_ptr {
                    (ptr, None)
                } else {
                    let ts = self.b.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        4,
                        2,
                    ));
                    let cur = self.b.use_var(self.trap_var.expect("trap var"));
                    self.b.ins().stack_store(cur, ts, 0);
                    (self.b.ins().stack_addr(self.ptr, ts, 0), Some(ts))
                };
                // Pass a 16-byte per-lane work pointer when accounted.
                let (work_ptr, work_slot) = if let Some(ptr) = self.work_ptr {
                    (ptr, None)
                } else if let Some(wv) = self.work_var {
                    let ws = self.b.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        16,
                        4,
                    ));
                    let cur = self.b.use_var(wv);
                    self.b.ins().stack_store(cur, ws, 0);
                    (self.b.ins().stack_addr(self.ptr, ws, 0), Some(ws))
                } else {
                    (trap_ptr, None)
                };
                let mut passed = vec![self.ctx, out, trap_ptr, work_ptr, self.active_mask];
                for arg in args {
                    passed.extend(self.words(arg));
                }
                self.b.ins().call(self.vcalls[*callee as usize], &passed);
                if let Some(ts) = trap_slot {
                    let updated = self.b.ins().stack_load(types::I32, ts, 0);
                    self.b.def_var(self.trap_var.expect("trap var"), updated);
                }
                if let Some(ws) = work_slot {
                    let updated = self.b.ins().stack_load(types::I32X4, ws, 0);
                    self.b.def_var(self.work_var.expect("work var"), updated);
                }
                res_tys
                    .iter()
                    .enumerate()
                    .map(|(k, &t)| self.b.ins().stack_load(t, slot, (k * 16) as i32))
                    .collect()
            }
            Op::Intrinsic(intrinsic, args) => self.intrinsic(*intrinsic, args),
            Op::If {
                condition,
                then,
                otherwise,
            } => self.lower_if(ty, condition, then, otherwise),
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => self.lower_match(ty, scrutinee, arms, otherwise),
            Op::Loop {
                count,
                bound,
                init,
                until,
                body,
            } => self.lower_loop(id, ty, *count, bound.as_ref(), init, until.as_ref(), body),
            Op::Spend(counted) => {
                let ran = self
                    .ran
                    .get(&counted.0)
                    .copied()
                    .unwrap_or_else(|| self.i32x4c(0));
                vec![self.spend_v4(ran)]
            }
            Op::Look => vec![self.look_v4()],
            Op::Carried => self.loops.last().expect("loop carried").0.clone(),
            Op::Index => vec![self.loops.last().expect("loop index").1],
            Op::Coord => {
                let (_, _, _, x_v4, y_v4_f, z_v4_f, _) = self.coords.expect("entry coords");
                let x_f = self.b.ins().fcvt_from_uint(types::F32X4, x_v4);
                let mut out = vec![x_f, y_v4_f];
                if ty == Type::Vec3 {
                    out.push(z_v4_f);
                }
                out
            }
            Op::Element => {
                let (_, _, _, x_v4, _, _, row_base_v4) = self.coords.expect("entry coords");
                vec![self.b.ins().iadd(row_base_v4, x_v4)]
            }
            Op::Domain => {
                let (w, h, d) = if let Some(c) = self.hoisted_ctx {
                    (c.width_v4, c.height_v4, c.depth_v4)
                } else {
                    let w = self
                        .b
                        .ins()
                        .load(types::I32, self.settled, self.ctx, offsets::WIDTH);
                    let h = self
                        .b
                        .ins()
                        .load(types::I32, self.settled, self.ctx, offsets::HEIGHT);
                    let d = self
                        .b
                        .ins()
                        .load(types::I32, self.settled, self.ctx, offsets::DEPTH);
                    (
                        self.b.ins().splat(types::I32X4, w),
                        self.b.ins().splat(types::I32X4, h),
                        self.b.ins().splat(types::I32X4, d),
                    )
                };
                match ty {
                    Type::Int => vec![w],
                    Type::Vec2 => vec![
                        self.b.ins().fcvt_from_uint(types::F32X4, w),
                        self.b.ins().fcvt_from_uint(types::F32X4, h),
                    ],
                    _ => vec![
                        self.b.ins().fcvt_from_uint(types::F32X4, w),
                        self.b.ins().fcvt_from_uint(types::F32X4, h),
                        self.b.ins().fcvt_from_uint(types::F32X4, d),
                    ],
                }
            }
            Op::Time => vec![if let Some(c) = self.hoisted_ctx {
                c.time_v4
            } else {
                let s = self
                    .b
                    .ins()
                    .load(types::F32, self.settled, self.ctx, offsets::TIME);
                self.b.ins().splat(types::F32X4, s)
            }],
            Op::Rate => vec![if let Some(c) = self.hoisted_ctx {
                c.rate_v4
            } else {
                let s = self
                    .b
                    .ins()
                    .load(types::F32, self.settled, self.ctx, offsets::RATE);
                self.b.ins().splat(types::F32X4, s)
            }],
            Op::Queued => vec![if let Some(c) = self.hoisted_ctx {
                c.queued_v4
            } else {
                let s = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, self.ctx, offsets::QUEUED);
                self.b.ins().splat(types::I32X4, s)
            }],
            Op::Pointer => {
                if let Some(c) = self.hoisted_ctx {
                    c.pointer_v4.to_vec()
                } else {
                    let x = self
                        .b
                        .ins()
                        .load(types::F32, self.settled, self.ctx, offsets::POINTER);
                    let y =
                        self.b
                            .ins()
                            .load(types::F32, self.settled, self.ctx, offsets::POINTER + 4);
                    vec![
                        self.b.ins().splat(types::F32X4, x),
                        self.b.ins().splat(types::F32X4, y),
                    ]
                }
            }
            Op::Wheel => {
                if let Some(c) = self.hoisted_ctx {
                    c.wheel_v4.to_vec()
                } else {
                    let x = self
                        .b
                        .ins()
                        .load(types::F32, self.settled, self.ctx, offsets::WHEEL);
                    let y =
                        self.b
                            .ins()
                            .load(types::F32, self.settled, self.ctx, offsets::WHEEL + 4);
                    vec![
                        self.b.ins().splat(types::F32X4, x),
                        self.b.ins().splat(types::F32X4, y),
                    ]
                }
            }
            Op::Pads => vec![if let Some(c) = self.hoisted_ctx {
                c.pads_v4
            } else {
                let s = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, self.ctx, offsets::PADS);
                self.b.ins().splat(types::I32X4, s)
            }],
            Op::Window => {
                if let Some(c) = self.hoisted_ctx {
                    c.window_v4.to_vec()
                } else {
                    let x = self
                        .b
                        .ins()
                        .load(types::F32, self.settled, self.ctx, offsets::WINDOW);
                    let y =
                        self.b
                            .ins()
                            .load(types::F32, self.settled, self.ctx, offsets::WINDOW + 4);
                    vec![
                        self.b.ins().splat(types::F32X4, x),
                        self.b.ins().splat(types::F32X4, y),
                    ]
                }
            }
            Op::Scale => vec![if let Some(c) = self.hoisted_ctx {
                c.scale_v4
            } else {
                let s = self
                    .b
                    .ins()
                    .load(types::F32, self.settled, self.ctx, offsets::SCALE);
                self.b.ins().splat(types::F32X4, s)
            }],
            Op::Stick(which) => {
                let which_v = self.words(which)[0];
                let mut rx = self.f32x4c(0.0);
                let mut ry = self.f32x4c(0.0);
                let base = self.b.ins().iadd_imm(self.ctx, offsets::STICKS as i64);
                let none = self.f32c(0.0);
                let zero = self.i32c(0);
                let last = self.i32c(2);
                for lane in 0..4u8 {
                    let w = self.b.ins().extractlane(which_v, lane);
                    let fl = self.b.ins().smax(w, zero);
                    let held = self.b.ins().smin(fl, last);
                    let off = self.b.ins().imul_imm(held, 8);
                    let wide = self.b.ins().sextend(self.ptr, off);
                    let at = self.b.ins().iadd(base, wide);
                    let inside = self.b.ins().icmp(IntCC::Equal, w, held);
                    let sx = self.b.ins().load(types::F32, self.settled, at, 0);
                    let sy = self.b.ins().load(types::F32, self.settled, at, 4);
                    let vx = self.b.ins().select(inside, sx, none);
                    let vy = self.b.ins().select(inside, sy, none);
                    rx = self.b.ins().insertlane(rx, vx, lane);
                    ry = self.b.ins().insertlane(ry, vy, lane);
                }
                vec![rx, ry]
            }
            Op::PointerDown => {
                let zero = self.i32c(0);
                let call = self.b.ins().call(self.button, &[self.ctx, zero]);
                let s = self.b.inst_results(call)[0];
                vec![self.b.ins().splat(types::I32X4, s)]
            }
            Op::Button(code) => self.call_ctx_i32_v4(self.button, self.words(code)[0]),
            Op::Key(code) => self.call_ctx_i32_v4(self.key, self.words(code)[0]),
            Op::Typed(k) => self.call_ctx_i32_v4(self.typed, self.words(k)[0]),
            Op::Count(input) => {
                let view = self.view_ptr(*input);
                let w = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_WIDTH);
                let h = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_HEIGHT);
                let d = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_DEPTH);
                let wh = self.b.ins().imul(w, h);
                let count = self.b.ins().imul(wh, d);
                vec![self.b.ins().splat(types::I32X4, count)]
            }
            Op::Size(input) => {
                let view = self.view_ptr(*input);
                let w = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_WIDTH);
                let h = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_HEIGHT);
                let d = self
                    .b
                    .ins()
                    .load(types::I32, self.settled, view, offsets::VIEW_DEPTH);
                match ty {
                    Type::Int => vec![self.b.ins().splat(types::I32X4, w)],
                    Type::Vec2 => {
                        let wf = self.b.ins().fcvt_from_uint(types::F32, w);
                        let hf = self.b.ins().fcvt_from_uint(types::F32, h);
                        vec![
                            self.b.ins().splat(types::F32X4, wf),
                            self.b.ins().splat(types::F32X4, hf),
                        ]
                    }
                    _ => {
                        let wf = self.b.ins().fcvt_from_uint(types::F32, w);
                        let hf = self.b.ins().fcvt_from_uint(types::F32, h);
                        let df = self.b.ins().fcvt_from_uint(types::F32, d);
                        vec![
                            self.b.ins().splat(types::F32X4, wf),
                            self.b.ins().splat(types::F32X4, hf),
                            self.b.ins().splat(types::F32X4, df),
                        ]
                    }
                }
            }
            Op::Sample(input) => {
                let tys = word_types(self.module, ty);
                let (x, _, _, x_v4, _, _, _) = self.coords.expect("entry coords");
                let view = self.settled_views[*input as usize];
                let wide = self.module.manifest.inputs[*input as usize]
                    .ty
                    .schema
                    .is_wide();
                if wide && tys.len() <= 4 {
                    // Fast path: if `x + 3 <= last_x`, all 4 elements lie
                    // contiguously in memory with zero per-lane clamp/mul!
                    let x_plus_3 = self.b.ins().iadd_imm(x, 3);
                    let in_row =
                        self.b
                            .ins()
                            .icmp(IntCC::UnsignedLessThanOrEqual, x_plus_3, view.last_x);
                    let fast_blk = self.b.create_block();
                    let slow_blk = self.b.create_block();
                    let join_blk = self.b.create_block();
                    let vtys: Vec<types::Type> = tys.iter().map(|&t| v4_type(t)).collect();
                    for &vt in &vtys {
                        self.b.append_block_param(join_blk, vt);
                    }
                    self.b.ins().brif(in_row, fast_blk, &[], slow_blk, &[]);

                    self.b.switch_to_block(fast_blk);
                    self.b.seal_block(fast_blk);
                    let idx0 = self.b.ins().iadd(view.row, x);
                    let elem_bytes = (tys.len() * 4) as i64;
                    let off_b = self.b.ins().imul_imm(idx0, elem_bytes);
                    let off = self.b.ins().uextend(self.ptr, off_b);
                    let addr = self.b.ins().iadd(view.words, off);
                    let fast_args: Vec<BlockArg> = if tys.len() == 1 {
                        let vec_val = self.b.ins().load(vtys[0], self.settled, addr, 0);
                        vec![vec_val.into()]
                    } else {
                        let stride = elem_bytes as i32;
                        let mut out_vecs: Vec<Value> =
                            vtys.iter().map(|&vt| self.zero_vec_for(vt)).collect();
                        for lane in 0..4u8 {
                            let l_off = i32::from(lane) * stride;
                            for (k, (&t, slot)) in tys.iter().zip(out_vecs.iter_mut()).enumerate() {
                                let s = self.b.ins().load(
                                    t,
                                    self.settled,
                                    addr,
                                    l_off + (k * 4) as i32,
                                );
                                *slot = self.b.ins().insertlane(*slot, s, lane);
                            }
                        }
                        out_vecs.into_iter().map(Into::into).collect()
                    };
                    self.b.ins().jump(join_blk, &fast_args);

                    self.b.switch_to_block(slow_blk);
                    self.b.seal_block(slow_blk);
                    let cx_v4 = self.b.ins().umin(x_v4, view.last_x_v4);
                    let row_v4 = self.b.ins().splat(types::I32X4, view.row);
                    let idx_v4 = self.b.ins().iadd(row_v4, cx_v4);
                    let slow_args: Vec<BlockArg> = self
                        .gather_elements(*input, idx_v4, None, &tys)
                        .into_iter()
                        .map(Into::into)
                        .collect();
                    self.b.ins().jump(join_blk, &slow_args);

                    self.b.switch_to_block(join_blk);
                    self.b.seal_block(join_blk);
                    return self.b.block_params(join_blk).to_vec();
                }
                let cx_v4 = self.b.ins().umin(x_v4, view.last_x_v4);
                let row_v4 = self.b.ins().splat(types::I32X4, view.row);
                let idx_v4 = self.b.ins().iadd(row_v4, cx_v4);
                self.gather_elements(*input, idx_v4, None, &tys)
            }
            Op::At(input, address) => {
                let tys = word_types(self.module, ty);
                if let Some(fast) = self.try_stencil_at(*input, address, &tys) {
                    return fast;
                }
                let idx_v4 = if !self.predicated
                    && self.ty(address) == Type::Int
                    && self.safety.in_bounds_rows_at.contains(&id)
                {
                    self.words(address)[0]
                } else {
                    self.address_index_v4(*input, address)
                };
                self.gather_elements(*input, idx_v4, None, &tys)
            }
            Op::Part { input, at, path } => {
                let tys = word_types(self.module, ty);
                let unit = self.module.manifest.inputs[*input as usize]
                    .ty
                    .schema
                    .uniform_encoding()
                    .map_or(4, |encoding| encoding.bytes() as i64);
                let within_v4 = self.part_offset_v4(*input, path, tys.len(), unit);
                let idx_v4 = match at {
                    Some(addr) => {
                        if !self.predicated
                            && self.ty(addr) == Type::Int
                            && self.safety.in_bounds_rows_at.contains(&id)
                        {
                            self.words(addr)[0]
                        } else {
                            self.address_index_v4(*input, addr)
                        }
                    }
                    None => {
                        let (_, _, _, x_v4, _, _, _) = self.coords.expect("entry coords");
                        let view = self.settled_views[*input as usize];
                        let cx_v4 = self.b.ins().umin(x_v4, view.last_x_v4);
                        let row_v4 = self.b.ins().splat(types::I32X4, view.row);
                        self.b.ins().iadd(row_v4, cx_v4)
                    }
                };
                self.gather_elements(*input, idx_v4, Some(within_v4), &tys)
            }
            Op::AtLinear(input, position) => {
                let tys = word_types(self.module, ty);
                let encoding = self.module.manifest.inputs[*input as usize]
                    .ty
                    .schema
                    .uniform_encoding()
                    .unwrap_or(Encoding::Word);
                let max_lanes = if self.ty(position) == Type::Vec3 {
                    8
                } else {
                    16
                };
                if encoding != Encoding::F16 && tys.len() <= max_lanes {
                    return self.linear_words_v4(*input, position, &tys);
                }
                let pos = self.words(position);
                let pos_ty = self.ty(position);
                let half = self.f32c(0.5);
                let idx_i = self.i32c(*input as i64);
                let out_ptr = self.b.ins().stack_addr(self.ptr, self.scratch, 0);
                let mut out_vecs: Vec<Value> =
                    tys.iter().map(|&t| self.zero_vec_for(v4_type(t))).collect();
                for lane in 0..4u8 {
                    let px = self.b.ins().extractlane(pos[0], lane);
                    let (py, pz) = match pos_ty {
                        Type::Float => (half, half),
                        Type::Vec2 => (self.b.ins().extractlane(pos[1], lane), half),
                        _ => (
                            self.b.ins().extractlane(pos[1], lane),
                            self.b.ins().extractlane(pos[2], lane),
                        ),
                    };
                    self.b
                        .ins()
                        .call(self.linear, &[self.ctx, idx_i, px, py, pz, out_ptr]);
                    for (k, (&t, slot)) in tys.iter().zip(out_vecs.iter_mut()).enumerate() {
                        let s = self.b.ins().stack_load(t, self.scratch, (k * 4) as i32);
                        *slot = self.b.ins().insertlane(*slot, s, lane);
                    }
                }
                out_vecs
            }
            _ => unreachable!("filtered by can_vectorize"),
        }
    }

    fn call_ctx_i32_v4(&mut self, func: FuncRef, code_v4: Value) -> Vec<Value> {
        let mut out = self.i32x4c(0);
        for lane in 0..4u8 {
            let c = self.b.ins().extractlane(code_v4, lane);
            let call = self.b.ins().call(func, &[self.ctx, c]);
            let r = self.b.inst_results(call)[0];
            out = self.b.ins().insertlane(out, r, lane);
        }
        vec![out]
    }

    fn lower_if(
        &mut self,
        ty: Type,
        condition: &entelechy_ir::ValueId,
        then: &entelechy_ir::Block,
        otherwise: &entelechy_ir::Block,
    ) -> Vec<Value> {
        let cond_word = self.words(condition)[0];
        let zero = self.i32x4c(0);
        let cond_mask = self.b.ins().icmp(IntCC::NotEqual, cond_word, zero);
        let saved_mask = self.active_mask;
        let saved_pred = self.predicated;
        self.predicated = true;
        let then_mask = self.b.ins().band(saved_mask, cond_mask);
        let else_mask = self.b.ins().band_not(saved_mask, cond_mask);
        let res_tys = v4_types(self.module, ty);

        // Coherent branch skipping for heavy arms; tiny pure arms run
        // branchlessly under `active_mask` + `bitselect` to avoid branch
        // overhead in tight stencil loops (e.g. border checks in fluid Jacobi).
        let then_vals = if is_tiny_branchless(&then.body) {
            self.active_mask = then_mask;
            self.block(&then.body);
            self.words(&then.result)
        } else {
            let run_blk = self.b.create_block();
            let join_blk = self.b.create_block();
            for &t in &res_tys {
                self.b.append_block_param(join_blk, t);
            }
            let any = self.b.ins().vany_true(then_mask);
            let zeros: Vec<BlockArg> = res_tys
                .iter()
                .map(|&t| self.zero_vec_for(t).into())
                .collect();
            self.b.ins().brif(any, run_blk, &[], join_blk, &zeros);
            self.b.switch_to_block(run_blk);
            self.b.seal_block(run_blk);
            self.active_mask = then_mask;
            self.block(&then.body);
            let args: Vec<BlockArg> = self
                .words(&then.result)
                .into_iter()
                .map(Into::into)
                .collect();
            self.b.ins().jump(join_blk, &args);
            self.b.switch_to_block(join_blk);
            self.b.seal_block(join_blk);
            self.b.block_params(join_blk).to_vec()
        };

        let else_vals = if is_tiny_branchless(&otherwise.body) {
            self.active_mask = else_mask;
            self.block(&otherwise.body);
            self.words(&otherwise.result)
        } else {
            let run_blk = self.b.create_block();
            let join_blk = self.b.create_block();
            for &t in &res_tys {
                self.b.append_block_param(join_blk, t);
            }
            let any = self.b.ins().vany_true(else_mask);
            let zeros: Vec<BlockArg> = res_tys
                .iter()
                .map(|&t| self.zero_vec_for(t).into())
                .collect();
            self.b.ins().brif(any, run_blk, &[], join_blk, &zeros);
            self.b.switch_to_block(run_blk);
            self.b.seal_block(run_blk);
            self.active_mask = else_mask;
            self.block(&otherwise.body);
            let args: Vec<BlockArg> = self
                .words(&otherwise.result)
                .into_iter()
                .map(Into::into)
                .collect();
            self.b.ins().jump(join_blk, &args);
            self.b.switch_to_block(join_blk);
            self.b.seal_block(join_blk);
            self.b.block_params(join_blk).to_vec()
        };

        self.active_mask = saved_mask;
        self.predicated = saved_pred;
        then_vals
            .into_iter()
            .zip(else_vals)
            .map(|(t, e)| self.vselect(cond_mask, t, e))
            .collect()
    }

    fn lower_match(
        &mut self,
        ty: Type,
        scrutinee: &entelechy_ir::ValueId,
        arms: &[(Vec<i32>, entelechy_ir::Block)],
        otherwise: &entelechy_ir::Block,
    ) -> Vec<Value> {
        let val = self.words(scrutinee)[0];
        let saved_mask = self.active_mask;
        let saved_pred = self.predicated;
        self.predicated = true;
        let res_tys = v4_types(self.module, ty);
        let mut remaining = saved_mask;
        let mut acc: Vec<Value> = res_tys.iter().map(|&t| self.zero_vec_for(t)).collect();

        for (patterns, arm) in arms {
            let mut hit: Option<Value> = None;
            for &pat in patterns {
                let p = self.i32x4c(i64::from(pat));
                let eq = self.b.ins().icmp(IntCC::Equal, val, p);
                hit = Some(match hit {
                    Some(prev) => self.b.ins().bor(prev, eq),
                    None => eq,
                });
            }
            let Some(hit_mask) = hit else {
                continue;
            };
            let arm_mask = self.b.ins().band(remaining, hit_mask);
            let run_blk = self.b.create_block();
            let join_blk = self.b.create_block();
            for &t in &res_tys {
                self.b.append_block_param(join_blk, t);
            }
            let any = self.b.ins().vany_true(arm_mask);
            let cur_args: Vec<BlockArg> = acc.iter().map(|&v| v.into()).collect();
            self.b.ins().brif(any, run_blk, &[], join_blk, &cur_args);
            self.b.switch_to_block(run_blk);
            self.b.seal_block(run_blk);
            self.active_mask = arm_mask;
            self.block(&arm.body);
            let arm_res = self.words(&arm.result);
            let merged: Vec<BlockArg> = arm_res
                .into_iter()
                .zip(acc.iter().copied())
                .map(|(a, b)| self.vselect(arm_mask, a, b).into())
                .collect();
            self.b.ins().jump(join_blk, &merged);
            self.b.switch_to_block(join_blk);
            self.b.seal_block(join_blk);
            acc = self.b.block_params(join_blk).to_vec();
            remaining = self.b.ins().band_not(remaining, arm_mask);
        }

        // Default arm for any lanes still in `remaining`.
        let run_blk = self.b.create_block();
        let join_blk = self.b.create_block();
        for &t in &res_tys {
            self.b.append_block_param(join_blk, t);
        }
        let any = self.b.ins().vany_true(remaining);
        let cur_args: Vec<BlockArg> = acc.iter().map(|&v| v.into()).collect();
        self.b.ins().brif(any, run_blk, &[], join_blk, &cur_args);
        self.b.switch_to_block(run_blk);
        self.b.seal_block(run_blk);
        self.active_mask = remaining;
        self.block(&otherwise.body);
        let def_res = self.words(&otherwise.result);
        let merged: Vec<BlockArg> = def_res
            .into_iter()
            .zip(acc.iter().copied())
            .map(|(a, b)| self.vselect(remaining, a, b).into())
            .collect();
        self.b.ins().jump(join_blk, &merged);
        self.b.switch_to_block(join_blk);
        self.b.seal_block(join_blk);
        self.active_mask = saved_mask;
        self.predicated = saved_pred;
        self.b.block_params(join_blk).to_vec()
    }

    /// Portable saturating unsigned 32-bit lane addition (works on both
    /// AArch64 NEON and x86_64 SSE4.1+).
    fn uadd_sat_i32x4(&mut self, a: Value, b: Value, cap: Value) -> Value {
        let sum = self.b.ins().iadd(a, b);
        let wrapped = self.b.ins().icmp(IntCC::UnsignedLessThan, sum, a);
        let clamped = self.b.ins().umin(sum, cap);
        self.vselect(wrapped, cap, clamped)
    }

    fn spend_v4(&mut self, ran_v4: Value) -> Value {
        let Some(budget) = self.budget else {
            return self.i32x4c(0);
        };
        let cur = if let Some(wv) = self.work_var {
            self.b.use_var(wv)
        } else if let Some(ptr) = self.work_ptr {
            self.b.ins().load(types::I32X4, self.flags, ptr, 0)
        } else {
            return self.i32x4c(0);
        };
        let masked_ran = self.b.ins().band(ran_v4, self.active_mask);
        let past = self.i32x4c(i64::from(budget.saturating_add(1)));
        let next = self.uadd_sat_i32x4(cur, masked_ran, past);
        if let Some(wv) = self.work_var {
            self.b.def_var(wv, next);
        } else if let Some(ptr) = self.work_ptr {
            self.b.ins().store(self.flags, next, ptr, 0);
        }
        let budget_v = self.i32x4c(i64::from(budget));
        let over = self
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, next, budget_v);
        self.trap_if_mask(over);
        self.b.ins().ushr_imm(over, 31)
    }

    fn look_v4(&mut self) -> Value {
        let Some(budget) = self.budget else {
            return self.i32x4c(0);
        };
        let cur = if let Some(wv) = self.work_var {
            self.b.use_var(wv)
        } else if let Some(ptr) = self.work_ptr {
            self.b.ins().load(types::I32X4, self.flags, ptr, 0)
        } else {
            return self.i32x4c(0);
        };
        let budget_v = self.i32x4c(i64::from(budget));
        let over = self.b.ins().icmp(IntCC::UnsignedGreaterThan, cur, budget_v);
        self.trap_if_mask(over);
        self.b.ins().ushr_imm(over, 31)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_loop(
        &mut self,
        id: entelechy_ir::ValueId,
        ty: Type,
        count: u32,
        bound: Option<&entelechy_ir::ValueId>,
        init: &entelechy_ir::ValueId,
        until: Option<&entelechy_ir::Block>,
        body: &entelechy_ir::Block,
    ) -> Vec<Value> {
        let saved_mask = self.active_mask;
        let saved_pred = self.predicated;
        self.predicated = true;
        let counting = self.budget.is_some();
        let zero_v = self.i32x4c(0);
        let count_v = self.i32x4c(i64::from(count));
        let limit_v = match bound {
            Some(b_id) => {
                let given = self.words(b_id)[0];
                let lo = self.b.ins().smax(given, zero_v);
                self.b.ins().smin(lo, count_v)
            }
            None => count_v,
        };
        let runs_v = self.b.ins().icmp(IntCC::SignedGreaterThan, limit_v, zero_v);
        let init_mask = self.b.ins().band(saved_mask, runs_v);
        let carried_tys = v4_types(self.module, ty);
        let init_words = self.words(init);

        let header = self.b.create_block();
        let body_blk = self.b.create_block();
        let exit = self.b.create_block();
        for &t in &carried_tys {
            self.b.append_block_param(header, t);
            self.b.append_block_param(exit, t);
        }
        self.b.append_block_param(header, types::I32); // scalar iter index
        self.b.append_block_param(header, types::I32X4); // loop active mask
        if counting {
            self.b.append_block_param(header, types::I32X4); // per-lane ran iterations
            self.b.append_block_param(exit, types::I32X4);
        }

        let zero_i = self.i32c(0);
        let mut init_args: Vec<BlockArg> = init_words.iter().map(|&v| v.into()).collect();
        let mut exit_init_args = init_args.clone();
        init_args.push(zero_i.into());
        init_args.push(init_mask.into());
        if counting {
            init_args.push(zero_v.into());
            exit_init_args.push(zero_v.into());
        }

        let any_init = self.b.ins().vany_true(init_mask);
        self.b
            .ins()
            .brif(any_init, header, &init_args, exit, &exit_init_args);

        self.b.switch_to_block(header);
        let hparams = self.b.block_params(header).to_vec();
        let n = carried_tys.len();
        let carried = hparams[..n].to_vec();
        let iter = hparams[n];
        let mut loop_mask = hparams[n + 1];
        let ran_v = if counting { hparams[n + 2] } else { zero_v };

        let iter_v4 = self.b.ins().splat(types::I32X4, iter);
        self.loops.push((carried.clone(), iter_v4));

        if let Some(until_blk) = until {
            self.active_mask = loop_mask;
            self.block(&until_blk.body);
            let done_word = self.words(&until_blk.result)[0];
            let done_mask = self.b.ins().icmp(IntCC::NotEqual, done_word, zero_v);
            loop_mask = self.b.ins().band_not(loop_mask, done_mask);
            let still_any = self.b.ins().vany_true(loop_mask);
            let mut carried_args: Vec<BlockArg> = carried.iter().map(|&v| v.into()).collect();
            if counting {
                carried_args.push(ran_v.into());
            }
            self.b
                .ins()
                .brif(still_any, body_blk, &[], exit, &carried_args);
        } else {
            self.b.ins().jump(body_blk, &[]);
        }

        self.b.switch_to_block(body_blk);
        self.b.seal_block(body_blk);
        self.active_mask = loop_mask;
        self.block(&body.body);
        let body_next = self.words(&body.result);
        // Freeze lanes that already exited; only active lanes update `carried`.
        let next_carried: Vec<Value> = body_next
            .into_iter()
            .zip(carried.iter().copied())
            .map(|(n_val, c_val)| self.vselect(loop_mask, n_val, c_val))
            .collect();
        let next_ran = if counting {
            let active_inc = self.b.ins().ushr_imm(loop_mask, 31);
            let max_u32 = self.i32x4c(i64::from(u32::MAX));
            self.uadd_sat_i32x4(ran_v, active_inc, max_u32)
        } else {
            zero_v
        };

        let next_iter = self.b.ins().iadd_imm(iter, 1);
        let next_iter_v4 = self.b.ins().splat(types::I32X4, next_iter);
        let under_limit = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThan, next_iter_v4, limit_v);
        let next_mask = self.b.ins().band(loop_mask, under_limit);
        let still_running = self.b.ins().vany_true(next_mask);

        let mut next_exit_args: Vec<BlockArg> = next_carried.iter().map(|&v| v.into()).collect();
        let mut again_args = next_exit_args.clone();
        again_args.push(next_iter.into());
        again_args.push(next_mask.into());
        if counting {
            again_args.push(next_ran.into());
            next_exit_args.push(next_ran.into());
        }

        self.b
            .ins()
            .brif(still_running, header, &again_args, exit, &next_exit_args);
        self.b.seal_block(header);
        self.loops.pop();

        self.b.switch_to_block(exit);
        self.b.seal_block(exit);
        self.active_mask = saved_mask;
        self.predicated = saved_pred;
        let eparams = self.b.block_params(exit).to_vec();
        if counting {
            self.ran.insert(id.0, eparams[n]);
        }
        eparams[..n].to_vec()
    }

    fn binary(
        &mut self,
        id: entelechy_ir::ValueId,
        op: BinaryOp,
        a: &entelechy_ir::ValueId,
        b: &entelechy_ir::ValueId,
    ) -> Vec<Value> {
        let (ta, tb) = (self.ty(a), self.ty(b));
        let (wa, wb) = (self.words(a), self.words(b));
        let int_like = ta.is_int_kind() || tb.is_int_kind();
        match op {
            BinaryOp::Add if int_like => self.zip2(&wa, &wb, |fx, x, y| {
                let sum = fx.b.ins().iadd(x, y);
                let sx = fx.b.ins().bxor(sum, x);
                let sy = fx.b.ins().bxor(sum, y);
                let ov = fx.b.ins().band(sx, sy);
                let ov_mask = fx.b.ins().sshr_imm(ov, 31);
                fx.trap_if_mask(ov_mask);
                sum
            }),
            BinaryOp::Sub if int_like => self.zip2(&wa, &wb, |fx, x, y| {
                let diff = fx.b.ins().isub(x, y);
                let xy = fx.b.ins().bxor(x, y);
                let xd = fx.b.ins().bxor(x, diff);
                let ov = fx.b.ins().band(xy, xd);
                let ov_mask = fx.b.ins().sshr_imm(ov, 31);
                fx.trap_if_mask(ov_mask);
                diff
            }),
            BinaryOp::Mul if int_like => self.zip2(&wa, &wb, |fx, x, y| {
                let mut res = fx.i32x4c(0);
                let mut any_ov = fx.i32c(0);
                for lane in 0..4u8 {
                    let sx = fx.b.ins().extractlane(x, lane);
                    let sy = fx.b.ins().extractlane(y, lane);
                    let sm = fx.b.ins().extractlane(fx.active_mask, lane);
                    let (v, ov) = fx.b.ins().smul_overflow(sx, sy);
                    let ov_i = fx.b.ins().uextend(types::I32, ov);
                    let masked_ov = fx.b.ins().band(ov_i, sm);
                    any_ov = fx.b.ins().bor(any_ov, masked_ov);
                    res = fx.b.ins().insertlane(res, v, lane);
                }
                fx.trap_if_scalar(any_ov);
                res
            }),
            BinaryOp::Div | BinaryOp::Rem if int_like => {
                let safe = !self.predicated && self.safety.safe_div_rem.contains(&id);
                self.zip2(&wa, &wb, |fx, x, y| {
                    let mut res = fx.i32x4c(0);
                    let mut any_bad = fx.i32c(0);
                    let one = fx.i32c(1);
                    for lane in 0..4u8 {
                        let sx = fx.b.ins().extractlane(x, lane);
                        let sy = fx.b.ins().extractlane(y, lane);
                        let divisor = if safe {
                            sy
                        } else {
                            let sm = fx.b.ins().extractlane(fx.active_mask, lane);
                            let zero = fx.b.ins().icmp_imm(IntCC::Equal, sy, 0);
                            let is_min = fx.b.ins().icmp_imm(IntCC::Equal, sx, i64::from(i32::MIN));
                            let minus1 = fx.b.ins().icmp_imm(IntCC::Equal, sy, -1);
                            let ov = fx.b.ins().band(is_min, minus1);
                            let bad = fx.b.ins().bor(zero, ov);
                            let bad_i = fx.b.ins().uextend(types::I32, bad);
                            let masked = fx.b.ins().band(bad_i, sm);
                            any_bad = fx.b.ins().bor(any_bad, masked);
                            fx.b.ins().select(bad, one, sy)
                        };
                        let q = if op == BinaryOp::Div {
                            fx.b.ins().sdiv(sx, divisor)
                        } else {
                            fx.b.ins().srem(sx, divisor)
                        };
                        res = fx.b.ins().insertlane(res, q, lane);
                    }
                    if !safe {
                        fx.trap_if_scalar(any_bad);
                    }
                    res
                })
            }
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                self.zip2(&wa, &wb, |fx, x, y| match op {
                    BinaryOp::Add => fx.b.ins().fadd(x, y),
                    BinaryOp::Sub => fx.b.ins().fsub(x, y),
                    BinaryOp::Mul => fx.b.ins().fmul(x, y),
                    _ => fx.b.ins().fdiv(x, y),
                })
            }
            BinaryOp::Rem => self.zip2(&wa, &wb, |fx, x, y| fx.binary_math4(BINARY4_FMOD, x, y)),
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
                let cmp = if ta.is_int_kind() {
                    let cc = match op {
                        BinaryOp::Less => IntCC::SignedLessThan,
                        BinaryOp::LessEqual => IntCC::SignedLessThanOrEqual,
                        BinaryOp::Greater => IntCC::SignedGreaterThan,
                        _ => IntCC::SignedGreaterThanOrEqual,
                    };
                    self.b.ins().icmp(cc, wa[0], wb[0])
                } else {
                    let cc = match op {
                        BinaryOp::Less => FloatCC::LessThan,
                        BinaryOp::LessEqual => FloatCC::LessThanOrEqual,
                        BinaryOp::Greater => FloatCC::GreaterThan,
                        _ => FloatCC::GreaterThanOrEqual,
                    };
                    self.b.ins().fcmp(cc, wa[0], wb[0])
                };
                vec![self.b.ins().ushr_imm(cmp, 31)]
            }
            BinaryOp::Equal | BinaryOp::NotEqual => {
                let mut all: Option<Value> = None;
                for (&x, &y) in wa.iter().zip(&wb) {
                    let same = if self.b.func.dfg.value_type(x) == types::I32X4 {
                        self.b.ins().icmp(IntCC::Equal, x, y)
                    } else {
                        self.b.ins().fcmp(FloatCC::Equal, x, y)
                    };
                    all = Some(match all {
                        Some(prior) => self.b.ins().band(prior, same),
                        None => same,
                    });
                }
                let word = self.b.ins().ushr_imm(all.expect("non-empty operand"), 31);
                if op == BinaryOp::NotEqual {
                    let one = self.i32x4c(1);
                    vec![self.b.ins().bxor(word, one)]
                } else {
                    vec![word]
                }
            }
            BinaryOp::And => vec![self.b.ins().band(wa[0], wb[0])],
            BinaryOp::Or => vec![self.b.ins().bor(wa[0], wb[0])],
            BinaryOp::BitAnd => self.zip2(&wa, &wb, |fx, x, y| fx.b.ins().band(x, y)),
            BinaryOp::BitOr => self.zip2(&wa, &wb, |fx, x, y| fx.b.ins().bor(x, y)),
            BinaryOp::BitXor => self.zip2(&wa, &wb, |fx, x, y| fx.b.ins().bxor(x, y)),
            BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Ushr => self.zip2(&wa, &wb, |fx, x, y| {
                let mut res = fx.i32x4c(0);
                for lane in 0..4u8 {
                    let sx = fx.b.ins().extractlane(x, lane);
                    let sy = fx.b.ins().extractlane(y, lane);
                    let c = fx.b.ins().band_imm(sy, 31);
                    let r = match op {
                        BinaryOp::Shl => fx.b.ins().ishl(sx, c),
                        BinaryOp::Shr => fx.b.ins().sshr(sx, c),
                        _ => fx.b.ins().ushr(sx, c),
                    };
                    res = fx.b.ins().insertlane(res, r, lane);
                }
                res
            }),
        }
    }

    fn intrinsic(&mut self, intrinsic: Intrinsic, args: &[entelechy_ir::ValueId]) -> Vec<Value> {
        let w: Vec<Vec<Value>> = args.iter().map(|a| self.words(a)).collect();
        let is_int = |fx: &Self, k: usize| fx.ty(&args[k]).is_int_kind();
        let map1 = |fx: &mut Self, f: &mut dyn FnMut(&mut Self, Value) -> Value| -> Vec<Value> {
            w[0].iter().map(|&v| f(fx, v)).collect()
        };
        match intrinsic {
            Intrinsic::Floor => map1(self, &mut |fx, v| fx.b.ins().floor(v)),
            Intrinsic::Ceil => map1(self, &mut |fx, v| fx.b.ins().ceil(v)),
            Intrinsic::Round => map1(self, &mut |fx, v| fx.b.ins().nearest(v)),
            Intrinsic::Sqrt => map1(self, &mut |fx, v| fx.b.ins().sqrt(v)),
            Intrinsic::Trunc => map1(self, &mut |fx, v| fx.b.ins().trunc(v)),
            Intrinsic::Fract => map1(self, &mut |fx, v| {
                let f = fx.b.ins().floor(v);
                fx.b.ins().fsub(v, f)
            }),
            Intrinsic::Abs if is_int(self, 0) => map1(self, &mut |fx, v| fx.b.ins().iabs(v)),
            Intrinsic::Abs => map1(self, &mut |fx, v| fx.b.ins().fabs(v)),
            Intrinsic::Sign if is_int(self, 0) => map1(self, &mut |fx, v| {
                let zero = fx.i32x4c(0);
                let one = fx.i32x4c(1);
                let minus = fx.i32x4c(-1);
                let pos = fx.b.ins().icmp(IntCC::SignedGreaterThan, v, zero);
                let neg = fx.b.ins().icmp(IntCC::SignedLessThan, v, zero);
                let lo = fx.vselect(neg, minus, zero);
                fx.vselect(pos, one, lo)
            }),
            Intrinsic::Sign => map1(self, &mut |fx, v| {
                let zero = fx.f32x4c(0.0);
                let one = fx.f32x4c(1.0);
                let minus = fx.f32x4c(-1.0);
                let pos = fx.b.ins().fcmp(FloatCC::GreaterThan, v, zero);
                let neg = fx.b.ins().fcmp(FloatCC::LessThan, v, zero);
                let lo = fx.fselect(neg, minus, zero);
                fx.fselect(pos, one, lo)
            }),
            Intrinsic::Fma => self.zip3(&w[0], &w[1], &w[2], |fx, a, b, c| fx.b.ins().fma(a, b, c)),
            Intrinsic::AddWrap => vec![self.b.ins().iadd(w[0][0], w[1][0])],
            Intrinsic::SubWrap => vec![self.b.ins().isub(w[0][0], w[1][0])],
            Intrinsic::MulWrap => vec![self.b.ins().imul(w[0][0], w[1][0])],
            Intrinsic::Ult => {
                let cmp = self.b.ins().icmp(IntCC::UnsignedLessThan, w[0][0], w[1][0]);
                vec![self.b.ins().ushr_imm(cmp, 31)]
            }
            Intrinsic::Popcount => self.per_lane_i32_1(w[0][0], |fx, v| fx.b.ins().popcnt(v)),
            Intrinsic::Clz => self.per_lane_i32_1(w[0][0], |fx, v| fx.b.ins().clz(v)),
            Intrinsic::Ctz => self.per_lane_i32_1(w[0][0], |fx, v| fx.b.ins().ctz(v)),
            Intrinsic::Rotl => self.per_lane_i32_2(w[0][0], w[1][0], |fx, a, b| {
                let c = fx.b.ins().band_imm(b, 31);
                fx.b.ins().rotl(a, c)
            }),
            Intrinsic::Rotr => self.per_lane_i32_2(w[0][0], w[1][0], |fx, a, b| {
                let c = fx.b.ins().band_imm(b, 31);
                fx.b.ins().rotr(a, c)
            }),
            Intrinsic::Mulhi => {
                self.per_lane_i32_2(w[0][0], w[1][0], |fx, a, b| fx.b.ins().smulhi(a, b))
            }
            Intrinsic::Umulhi => {
                self.per_lane_i32_2(w[0][0], w[1][0], |fx, a, b| fx.b.ins().umulhi(a, b))
            }
            Intrinsic::Udiv | Intrinsic::Urem => {
                let mut res = self.i32x4c(0);
                let mut any_bad = self.i32c(0);
                let one = self.i32c(1);
                for lane in 0..4u8 {
                    let sx = self.b.ins().extractlane(w[0][0], lane);
                    let sy = self.b.ins().extractlane(w[1][0], lane);
                    let sm = self.b.ins().extractlane(self.active_mask, lane);
                    let zero = self.b.ins().icmp_imm(IntCC::Equal, sy, 0);
                    let bad_i = self.b.ins().uextend(types::I32, zero);
                    let masked = self.b.ins().band(bad_i, sm);
                    any_bad = self.b.ins().bor(any_bad, masked);
                    let divisor = self.b.ins().select(zero, one, sy);
                    let q = if intrinsic == Intrinsic::Udiv {
                        self.b.ins().udiv(sx, divisor)
                    } else {
                        self.b.ins().urem(sx, divisor)
                    };
                    res = self.b.ins().insertlane(res, q, lane);
                }
                self.trap_if_scalar(any_bad);
                vec![res]
            }
            Intrinsic::Bits => vec![self.b.ins().bitcast(types::I32X4, MemFlags::new(), w[0][0])],
            Intrinsic::FromBits => {
                vec![self.b.ins().bitcast(types::F32X4, MemFlags::new(), w[0][0])]
            }
            Intrinsic::StopGrad => w[0].clone(),
            Intrinsic::Min if is_int(self, 0) => {
                self.zip2(&w[0], &w[1], |fx, x, y| fx.b.ins().smin(x, y))
            }
            Intrinsic::Max if is_int(self, 0) => {
                self.zip2(&w[0], &w[1], |fx, x, y| fx.b.ins().smax(x, y))
            }
            Intrinsic::Min => self.zip2(&w[0], &w[1], |fx, x, y| fx.fmin_v4(x, y)),
            Intrinsic::Max => self.zip2(&w[0], &w[1], |fx, x, y| fx.fmax_v4(x, y)),
            Intrinsic::Clamp if is_int(self, 0) => {
                self.zip3(&w[0], &w[1], &w[2], |fx, v, lo, hi| {
                    let a = fx.b.ins().smax(v, lo);
                    fx.b.ins().smin(a, hi)
                })
            }
            Intrinsic::Clamp => self.zip3(&w[0], &w[1], &w[2], |fx, v, lo, hi| {
                let a = fx.fmax_v4(v, lo);
                fx.fmin_v4(a, hi)
            }),
            Intrinsic::Mix => self.zip3(&w[0], &w[1], &w[2], |fx, a, b, t| {
                let span = fx.b.ins().fsub(b, a);
                let scaled = fx.b.ins().fmul(span, t);
                fx.b.ins().fadd(a, scaled)
            }),
            Intrinsic::ToFloat => map1(self, &mut |fx, v| {
                if fx.b.func.dfg.value_type(v) == types::F32X4 {
                    v
                } else {
                    fx.b.ins().fcvt_from_sint(types::F32X4, v)
                }
            }),
            Intrinsic::ToInt => {
                if matches!(self.ty(&args[0]), Type::Int | Type::Bool) {
                    vec![w[0][0]]
                } else {
                    map1(self, &mut |fx, v| {
                        fx.b.ins().fcvt_to_sint_sat(types::I32X4, v)
                    })
                }
            }
            Intrinsic::Step => self.zip2(&w[0], &w[1], |fx, edge, x| {
                let ge = fx.b.ins().fcmp(FloatCC::GreaterThanOrEqual, x, edge);
                let one = fx.f32x4c(1.0);
                let zero = fx.f32x4c(0.0);
                fx.fselect(ge, one, zero)
            }),
            Intrinsic::Smoothstep => self.zip3(&w[0], &w[1], &w[2], |fx, lo, hi, x| {
                let num = fx.b.ins().fsub(x, lo);
                let den = fx.b.ins().fsub(hi, lo);
                let t = fx.b.ins().fdiv(num, den);
                let zero = fx.f32x4c(0.0);
                let one = fx.f32x4c(1.0);
                let t = fx.fmax_v4(t, zero);
                let t = fx.fmin_v4(t, one);
                let two = fx.f32x4c(2.0);
                let three = fx.f32x4c(3.0);
                let tt = fx.b.ins().fmul(t, t);
                let twice = fx.b.ins().fmul(two, t);
                let rest = fx.b.ins().fsub(three, twice);
                fx.b.ins().fmul(tt, rest)
            }),
            Intrinsic::Sin => map1(self, &mut |fx, v| fx.unary_math4(UNARY4_SIN, v)),
            Intrinsic::Cos => map1(self, &mut |fx, v| fx.unary_math4(UNARY4_COS, v)),
            Intrinsic::Tan => map1(self, &mut |fx, v| fx.unary_math4(UNARY4_TAN, v)),
            Intrinsic::Asin => map1(self, &mut |fx, v| fx.unary_math4(UNARY4_ASIN, v)),
            Intrinsic::Acos => map1(self, &mut |fx, v| fx.unary_math4(UNARY4_ACOS, v)),
            Intrinsic::Atan => map1(self, &mut |fx, v| fx.unary_math4(UNARY4_ATAN, v)),
            Intrinsic::Exp => map1(self, &mut |fx, v| fx.unary_math4(UNARY4_EXP, v)),
            Intrinsic::Log => map1(self, &mut |fx, v| fx.unary_math4(UNARY4_LOG, v)),
            Intrinsic::Exp2 => map1(self, &mut |fx, v| fx.unary_math4(UNARY4_EXP2, v)),
            Intrinsic::Log2 => map1(self, &mut |fx, v| fx.unary_math4(UNARY4_LOG2, v)),
            Intrinsic::Sinh => map1(self, &mut |fx, v| fx.unary_math4(UNARY4_SINH, v)),
            Intrinsic::Cosh => map1(self, &mut |fx, v| fx.unary_math4(UNARY4_COSH, v)),
            Intrinsic::Tanh => map1(self, &mut |fx, v| fx.unary_math4(UNARY4_TANH, v)),
            Intrinsic::Pow => {
                self.zip2(&w[0], &w[1], |fx, x, y| fx.binary_math4(BINARY4_POW, x, y))
            }
            Intrinsic::Atan2 => {
                vec![self.binary_math4(BINARY4_ATAN2, w[0][0], w[1][0])]
            }
            Intrinsic::ToDouble | Intrinsic::ToLong => unreachable!("filtered by can_vectorize"),
        }
    }

    fn per_lane_i32_1(
        &mut self,
        v: Value,
        mut f: impl FnMut(&mut Self, Value) -> Value,
    ) -> Vec<Value> {
        let mut res = self.i32x4c(0);
        for lane in 0..4u8 {
            let s = self.b.ins().extractlane(v, lane);
            let r = f(self, s);
            res = self.b.ins().insertlane(res, r, lane);
        }
        vec![res]
    }

    fn per_lane_i32_2(
        &mut self,
        a: Value,
        b: Value,
        mut f: impl FnMut(&mut Self, Value, Value) -> Value,
    ) -> Vec<Value> {
        let mut res = self.i32x4c(0);
        for lane in 0..4u8 {
            let sa = self.b.ins().extractlane(a, lane);
            let sb = self.b.ins().extractlane(b, lane);
            let r = f(self, sa, sb);
            res = self.b.ins().insertlane(res, r, lane);
        }
        vec![res]
    }
}

fn collect_indexed(body: &[Instruction]) -> std::collections::HashSet<u32> {
    fn walk(body: &[Instruction], out: &mut std::collections::HashSet<u32>) {
        for instruction in body {
            if let Op::Subscript(array, _) = instruction.op {
                out.insert(array.0);
            }
            for block in instruction.op.blocks() {
                walk(&block.body, out);
            }
        }
    }
    let mut out = std::collections::HashSet::new();
    walk(body, &mut out);
    out
}
