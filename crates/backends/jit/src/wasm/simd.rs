//! 4-wide WebAssembly `v128` SPMD SIMD compiler for `Mode::Map` Kernels.
//!
//! Compiles eligible 32-bit `Mode::Map` Kernels (including helper functions,
//! structured divergent `If`/`Match`/`Loop` control flow, raw vector-mask
//! booleans, `ConstMatchTable` rodata LUTs, row-invariant LICM, 2D stencil
//! fast loads, and 4-lane batch transcendentals) into standard WebAssembly 2.0
//! `v128` SIMD functions matching `entelechy-cpu` bit-for-bit.
//!
//! On any speculative integer overflow, division by zero, or work-budget
//! threshold crossing, the SIMD loop stops BEFORE storing that quad and
//! returns the count of completed elements (multiple of 4), allowing the
//! scalar entry to replay from the exact failing quad and report the exact
//! `(x, y, z)` failure coordinate.

use std::collections::{HashMap, HashSet};

use entelechy_abi::{Encoding, Scalar, Type, encoding};
use entelechy_ir::{
    BinaryOp, Block, Function, Instruction, Intrinsic, Mode, Module, Op, Step, UnaryOp, ValueId,
};

use super::encode::{Body, Signature, Val, signed, unsigned};
use super::translate::Shared;
use crate::analysis::{
    RowInvariantPlan, SignedDivMagic, can_inline_linear, collect_called_fns, collect_constants,
    collect_global_safe_ints, collect_mask_bools, collect_row_invariant, collect_stencil_2d,
    collect_types, collect_uniform_vals, port_encoding, pure_row_inv_functions,
    scalar_if_is_select_safe, signed_div_magic,
};
use crate::layout::{self, ConstMatchTable, const_match_table, field_offset, holds_wide};
use crate::offsets;

// =============================================================================
// Core WebAssembly Opcodes
// =============================================================================

const BLOCK: u8 = 0x02;
const LOOP: u8 = 0x03;
const IF: u8 = 0x04;
const ELSE: u8 = 0x05;
const END: u8 = 0x0b;
const BR: u8 = 0x0c;
const BR_IF: u8 = 0x0d;
const RETURN: u8 = 0x0f;
const CALL: u8 = 0x10;
const CALL_INDIRECT: u8 = 0x11;
const SELECT: u8 = 0x1b;
const LOCAL_GET: u8 = 0x20;
const LOCAL_SET: u8 = 0x21;
const GLOBAL_GET: u8 = 0x23;
const I32_LOAD: u8 = 0x28;
const I64_LOAD: u8 = 0x29;
const I32_LOAD8_S: u8 = 0x2c;
const I32_LOAD8_U: u8 = 0x2d;
const I32_LOAD16_S: u8 = 0x2e;
const I32_LOAD16_U: u8 = 0x2f;
const I32_STORE: u8 = 0x36;
const I64_STORE: u8 = 0x37;
const I32_CONST: u8 = 0x41;
const F32_CONST: u8 = 0x43;
const I32_EQZ: u8 = 0x45;
const I32_NE: u8 = 0x47;
const I32_LT_U: u8 = 0x49;
const I32_GT_S: u8 = 0x4a;
const I32_LE_U: u8 = 0x4d;
const I32_GE_S: u8 = 0x4e;
const I32_GE_U: u8 = 0x4f;
const I32_CLZ: u8 = 0x67;
const I32_CTZ: u8 = 0x68;
const I32_POPCNT: u8 = 0x69;
const I32_ADD: u8 = 0x6a;
const I32_SUB: u8 = 0x6b;
const I32_MUL: u8 = 0x6c;
const I32_DIV_S: u8 = 0x6d;
const I32_DIV_U: u8 = 0x6e;
const I32_REM_S: u8 = 0x6f;
const I32_REM_U: u8 = 0x70;
const I32_AND: u8 = 0x71;
const I32_SHL: u8 = 0x74;
const I32_SHR_S: u8 = 0x75;
const I32_SHR_U: u8 = 0x76;
const I32_ROTL: u8 = 0x77;
const I32_ROTR: u8 = 0x78;
const I64_ADD: u8 = 0x7c;
const I64_EXTEND_I32_U: u8 = 0xad;
const F32_CONVERT_I32_S: u8 = 0xb2;
const F32_CONVERT_I32_U: u8 = 0xb3;
const F32_MUL: u8 = 0x94;
const F32_MAX: u8 = 0x97;
const I32_REINTERPRET_F32: u8 = 0xbc;

// =============================================================================
// WebAssembly 2.0 Fixed-Width SIMD (`0xfd` prefix) Sub-Opcodes
// =============================================================================

const SIMD_PREFIX: u8 = 0xfd;

const V128_LOAD: u32 = 0;
const V128_LOAD32_SPLAT: u32 = 9;
const V128_STORE: u32 = 11;
const V128_CONST: u32 = 12;
const I8X16_SHUFFLE: u32 = 13;
const I32X4_SPLAT: u32 = 17;
const F32X4_SPLAT: u32 = 19;
const I32X4_EXTRACT_LANE: u32 = 27;
const I32X4_REPLACE_LANE: u32 = 28;
const F32X4_EXTRACT_LANE: u32 = 31;
const F32X4_REPLACE_LANE: u32 = 32;

const I32X4_EQ: u32 = 55;
const I32X4_NE: u32 = 56;
const I32X4_LT_S: u32 = 57;
const I32X4_LT_U: u32 = 58;
const I32X4_GT_S: u32 = 59;
const I32X4_LE_S: u32 = 61;
const I32X4_GE_S: u32 = 63;
const I32X4_GE_U: u32 = 64;

const F32X4_EQ: u32 = 65;
const F32X4_NE: u32 = 66;
const F32X4_LT: u32 = 67;
const F32X4_GT: u32 = 68;
const F32X4_LE: u32 = 69;
const F32X4_GE: u32 = 70;

const V128_NOT: u32 = 77;
const V128_AND: u32 = 78;
const V128_ANDNOT: u32 = 79;
const V128_OR: u32 = 80;
const V128_XOR: u32 = 81;
const V128_BITSELECT: u32 = 82;
const V128_ANY_TRUE: u32 = 83;

const V128_LOAD32_ZERO: u32 = 92;
const V128_LOAD64_ZERO: u32 = 93;

const F32X4_CEIL: u32 = 103;
const F32X4_FLOOR: u32 = 104;
const F32X4_TRUNC: u32 = 105;
const F32X4_NEAREST: u32 = 106;

const I16X8_EXTEND_LOW_I8X16_S: u32 = 135;
const I16X8_EXTEND_LOW_I8X16_U: u32 = 137;
const I32X4_EXTEND_LOW_I16X8_S: u32 = 167;
const I32X4_EXTEND_LOW_I16X8_U: u32 = 169;

const I32X4_ABS: u32 = 160;
const I32X4_NEG: u32 = 161;
const I32X4_SHL: u32 = 171;
const I32X4_SHR_S: u32 = 172;
const I32X4_SHR_U: u32 = 173;
const I32X4_ADD: u32 = 174;
const I32X4_SUB: u32 = 177;
const I32X4_MUL: u32 = 181;
const I32X4_MIN_S: u32 = 182;
const I32X4_MIN_U: u32 = 183;
const I32X4_MAX_S: u32 = 184;
const I32X4_MAX_U: u32 = 185;

const I64X2_EXTMUL_LOW_I32X4_S: u32 = 220;
const I64X2_EXTMUL_HIGH_I32X4_S: u32 = 221;
const I64X2_EXTMUL_LOW_I32X4_U: u32 = 222;
const I64X2_EXTMUL_HIGH_I32X4_U: u32 = 223;

const F32X4_ABS: u32 = 224;
const F32X4_NEG: u32 = 225;
const F32X4_SQRT: u32 = 227;
const F32X4_ADD: u32 = 228;
const F32X4_SUB: u32 = 229;
const F32X4_MUL: u32 = 230;
const F32X4_DIV: u32 = 231;
const F32X4_MIN: u32 = 232;
const F32X4_MAX: u32 = 233;

const I32X4_TRUNC_SAT_F32X4_S: u32 = 248;
const I32X4_TRUNC_SAT_F32X4_U: u32 = 249;
const F32X4_CONVERT_I32X4_S: u32 = 250;
const F32X4_CONVERT_I32X4_U: u32 = 251;

// =============================================================================
// Eligibility & Function Metadata
// =============================================================================

struct FnMeta {
    types: Vec<Type>,
    uniform: Vec<bool>,
    mask_bools: Vec<bool>,
    global_safe_arith: HashSet<u32>,
    global_safe_div: HashSet<u32>,
    stencil_2d: HashMap<u32, (i32, i32)>,
    const_tables: HashMap<u32, ConstMatchTable>,
    const_arrays: HashMap<u32, Vec<u32>>,
    read_inputs: HashSet<u32>,
    has_trap: bool,
    max_subscript_lanes: usize,
    max_linear_words: usize,
}

#[derive(Clone, Copy)]
struct SettledView {
    words: u32,
    element: u32,
    width: u32,
    height: u32,
    last_x: u32,
    last_y: u32,
    last_z: u32,
    last_elem: u32,
    row: u32,
}

/// Attempts to emit 4-wide `v128` SIMD helper functions + `SimdEntry` for an
/// eligible `Mode::Map` module. Returns `Some((functions, entry_func_index))`.
pub(crate) fn try_compile(
    module: &Module,
    safety: &entelechy_ir::proof::SafetyFacts,
    shared: &mut Shared,
    helpers: &HashMap<&'static str, u32>,
    first_func_idx: u32,
) -> Option<(Vec<(u32, Body)>, u32)> {
    if module.manifest.mode != Mode::Map {
        return None;
    }
    for port in module
        .manifest
        .inputs
        .iter()
        .chain(&module.manifest.outputs)
    {
        if holds_wide(module, port.element()) {
            return None;
        }
    }
    for param in &module.manifest.params {
        if holds_wide(module, param.ty) {
            return None;
        }
    }

    let pure_fns = pure_row_inv_functions(module, safety);
    let mut called = HashSet::new();
    collect_called_fns(module, &module.entry.body, &mut called);
    let mut helper_metas: Vec<Option<FnMeta>> = (0..module.functions.len()).map(|_| None).collect();
    let mut any_trap = false;

    for (idx, meta_slot) in helper_metas.iter_mut().enumerate() {
        if !called.contains(&idx) {
            continue;
        }
        let func = &module.functions[idx];
        for &arg_ty in &func.args {
            if holds_wide(module, arg_ty) {
                return None;
            }
        }
        if holds_wide(module, func.result_type()) {
            return None;
        }
        let meta = analyze_function(module, func, &safety.functions[idx], &pure_fns, false)?;
        any_trap |= meta.has_trap;
        *meta_slot = Some(meta);
    }

    let mut entry_meta = analyze_function(module, &module.entry, &safety.entry, &pure_fns, true)?;
    any_trap |= entry_meta.has_trap;

    // Row-invariant LICM analysis for entry point.
    let entry_row_inv = collect_row_invariant(
        module,
        &module.entry,
        &safety.entry,
        &entry_meta.global_safe_arith,
        &entry_meta.global_safe_div,
        &pure_fns,
        &entry_meta.types,
        128,
    );

    // Map IR function index -> WASM function index for SIMD helpers.
    let mut vfn_indices: Vec<Option<u32>> = vec![None; module.functions.len()];
    let mut vfn_sigs: Vec<Option<u32>> = vec![None; module.functions.len()];
    let mut next_idx = first_func_idx;
    for idx in 0..module.functions.len() {
        if helper_metas[idx].is_some() {
            vfn_indices[idx] = Some(next_idx);
            let func = &module.functions[idx];
            let mut params = vec![Val::I32, Val::V128, Val::I32, Val::I32, Val::I32];
            for &arg_ty in &func.args {
                let n = layout::lanes(module, arg_ty).len();
                params.extend(std::iter::repeat_n(Val::V128, n));
            }
            let sig_idx = shared.type_index(Signature {
                params,
                results: Vec::new(),
            });
            vfn_sigs[idx] = Some(sig_idx);
            next_idx += 1;
        }
    }

    let mut out_funcs: Vec<(u32, Body)> = Vec::new();

    for idx in 0..module.functions.len() {
        let Some(mut meta) = helper_metas[idx].take() else {
            continue;
        };
        let sig_idx = vfn_sigs[idx].unwrap();
        let body = emit_simd_function(
            module,
            &module.functions[idx],
            &safety.functions[idx],
            false,
            &mut meta,
            None,
            any_trap,
            shared,
            helpers,
            &vfn_indices,
        );
        out_funcs.push((sig_idx, body));
    }

    let entry_sig = shared.type_index(Signature {
        params: vec![Val::I32; 6],
        results: vec![Val::I32],
    });
    let entry_body = emit_simd_function(
        module,
        &module.entry,
        &safety.entry,
        true,
        &mut entry_meta,
        Some(&entry_row_inv),
        any_trap,
        shared,
        helpers,
        &vfn_indices,
    );
    let entry_func_idx = next_idx;
    out_funcs.push((entry_sig, entry_body));

    Some((out_funcs, entry_func_idx))
}

fn analyze_function(
    module: &Module,
    func: &Function,
    safety: &entelechy_ir::proof::FunctionSafety,
    pure_fns: &[bool],
    is_entry: bool,
) -> Option<FnMeta> {
    let slots = func.slot_count();
    let mut types = vec![Type::Float; slots];
    collect_types(&func.body, &mut types);
    for &ty in &types {
        if holds_wide(module, ty) {
            return None;
        }
    }
    let mut uniform = vec![false; slots];
    collect_uniform_vals(&func.body, !is_entry, pure_fns, &mut uniform);
    let mask_bools = collect_mask_bools(func, &types);
    let (global_safe_arith, global_safe_div) = collect_global_safe_ints(module, func, &types);
    let stencil_2d = collect_stencil_2d(&func.body);
    let mut constants: HashMap<u32, Vec<u32>> = HashMap::new();
    collect_constants(module, &func.body, &types, &mut constants);

    let mut meta = FnMeta {
        types,
        uniform,
        mask_bools,
        global_safe_arith,
        global_safe_div,
        stencil_2d,
        const_tables: HashMap::new(),
        const_arrays: HashMap::new(),
        read_inputs: HashSet::new(),
        has_trap: false,
        max_subscript_lanes: 0,
        max_linear_words: 0,
    };

    check_block(module, safety, &func.body, &constants, &mut meta)?;
    Some(meta)
}

fn check_block(
    module: &Module,
    safety: &entelechy_ir::proof::FunctionSafety,
    body: &[Instruction],
    constants: &HashMap<u32, Vec<u32>>,
    meta: &mut FnMeta,
) -> Option<()> {
    for inst in body {
        if holds_wide(module, inst.ty) {
            return None;
        }
        match &inst.op {
            Op::Clock
            | Op::AtFiltered { .. }
            | Op::Put(..)
            | Op::Emit(..)
            | Op::Lanes { .. }
            | Op::Exchange(..)
            | Op::Lane
            | Op::Meet(_) => return None,

            Op::Const(_)
            | Op::Param(_)
            | Op::Arg(_)
            | Op::Coord
            | Op::Domain
            | Op::Element
            | Op::Time
            | Op::Rate
            | Op::Queued
            | Op::Pointer
            | Op::PointerDown
            | Op::Wheel
            | Op::Pads
            | Op::Window
            | Op::Scale
            | Op::Key(_)
            | Op::Button(_)
            | Op::Typed(_)
            | Op::Stick(_)
            | Op::Count(_)
            | Op::Size(_)
            | Op::Carried
            | Op::Index
            | Op::Spend(_)
            | Op::Extract(..)
            | Op::Construct(..)
            | Op::Call(..) => {}

            Op::Look => {
                meta.has_trap = true;
            }
            Op::Each { body, .. } => {
                check_block(module, safety, &body.body, constants, meta)?;
            }

            Op::Sample(input) | Op::At(input, _) | Op::Part { input, .. } => {
                meta.read_inputs.insert(*input);
            }
            Op::AtLinear(input, position) => {
                meta.read_inputs.insert(*input);
                let words = module.manifest.inputs[*input as usize]
                    .ty
                    .schema
                    .value_words();
                let enc = port_encoding(module, *input);
                let pos_ty = meta.types[position.0 as usize];
                if !can_inline_linear(enc, pos_ty, inst.ty, words) {
                    meta.max_linear_words = meta.max_linear_words.max(words);
                }
            }
            Op::Subscript(array, _) => {
                if let Some(words) = constants.get(&array.0) {
                    meta.const_arrays.insert(array.0, words.clone());
                } else {
                    let n = layout::lanes(module, meta.types[array.0 as usize]).len();
                    meta.max_subscript_lanes = meta.max_subscript_lanes.max(n);
                }
            }
            Op::Unary(UnaryOp::Neg, a) => {
                if meta.types[a.0 as usize].is_int_kind()
                    && !safety.no_overflow_int.contains(&inst.id)
                    && !meta.global_safe_arith.contains(&inst.id.0)
                {
                    meta.has_trap = true;
                }
            }
            Op::Unary(UnaryOp::Not, _) => {}
            Op::Binary(op, a, b) => {
                let ta = meta.types[a.0 as usize];
                if ta.is_int_kind() {
                    match op {
                        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => {
                            if !safety.no_overflow_int.contains(&inst.id)
                                && !meta.global_safe_arith.contains(&inst.id.0)
                            {
                                meta.has_trap = true;
                            }
                        }
                        BinaryOp::Div | BinaryOp::Rem => {
                            let const_safe = constants
                                .get(&b.0)
                                .and_then(|w| w.first().copied())
                                .is_some_and(|d| d != 0 && d != u32::MAX);
                            if !const_safe
                                && !safety.safe_div_rem.contains(&inst.id)
                                && !meta.global_safe_div.contains(&inst.id.0)
                            {
                                meta.has_trap = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            Op::Intrinsic(intrinsic, args) => {
                for a in args {
                    if holds_wide(module, meta.types[a.0 as usize]) {
                        return None;
                    }
                }
                if matches!(intrinsic, Intrinsic::ToDouble | Intrinsic::ToLong) {
                    return None;
                }
                if matches!(intrinsic, Intrinsic::Udiv | Intrinsic::Urem)
                    && !safety.safe_div_rem.contains(&inst.id)
                    && !meta.global_safe_div.contains(&inst.id.0)
                {
                    meta.has_trap = true;
                }
            }
            Op::If {
                then, otherwise, ..
            } => {
                check_block(module, safety, &then.body, constants, meta)?;
                check_block(module, safety, &otherwise.body, constants, meta)?;
            }
            Op::Match {
                arms, otherwise, ..
            } => {
                if let Some(tbl) =
                    const_match_table(module, inst.ty, arms, otherwise, constants, &meta.types)
                {
                    meta.const_tables.insert(inst.id.0, tbl);
                } else {
                    for (_, arm) in arms {
                        check_block(module, safety, &arm.body, constants, meta)?;
                    }
                    check_block(module, safety, &otherwise.body, constants, meta)?;
                }
            }
            Op::Loop {
                init, body, until, ..
            } => {
                if holds_wide(module, meta.types[init.0 as usize]) {
                    return None;
                }
                check_block(module, safety, &body.body, constants, meta)?;
                if let Some(u) = until {
                    check_block(module, safety, &u.body, constants, meta)?;
                }
            }
        }
    }
    Some(())
}

// =============================================================================
// WebAssembly `v128` Emitter
// =============================================================================

struct Sfx<'a> {
    module: &'a Module,
    safety: &'a entelechy_ir::proof::FunctionSafety,
    shared: &'a mut Shared,
    helpers: &'a HashMap<&'static str, u32>,
    vfn_indices: &'a [Option<u32>],
    types: &'a [Type],
    uniform: &'a [bool],
    mask_bools: &'a [bool],
    global_safe_arith: &'a HashSet<u32>,
    global_safe_div: &'a HashSet<u32>,
    stencil_2d: &'a HashMap<u32, (i32, i32)>,
    const_tables: &'a HashMap<u32, ConstMatchTable>,
    const_table_offsets: HashMap<u32, u32>,
    const_array_offsets: HashMap<u32, u32>,

    code: Vec<u8>,
    num_params: u32,
    locals: Vec<Val>,

    ctx: u32,         // i32
    views_ptr: u32,   // i32
    params_ptr: u32,  // i32
    scratch_ptr: u32, // i32
    active: u32,      // v128
    trap: u32,        // v128
    work: u32,        // v128
    any_trap: bool,
    counts_work: bool,
    predicated: bool,

    // Entry-only coordinates
    is_entry: bool,
    x_cur: u32,    // i32
    x_vec: u32,    // v128 (i32x4)
    y_vec: u32,    // v128 (i32x4)
    z_vec: u32,    // v128 (i32x4)
    coord_x: u32,  // v128 (f32x4)
    coord_y: u32,  // v128 (f32x4)
    coord_z: u32,  // v128 (f32x4)
    row_base: u32, // i32: (z * ctx.height + y) * ctx.width
    zero_v: u32,   // v128 = [0; 4]
    ones_v: u32,   // v128 = [1; 4]
    all_ones: u32, // v128 = [-1; 4]

    // Per-thread mutable scratch offsets in `ctx.scratch`
    math_a_off: u32,     // 16 B
    math_b_off: u32,     // 16 B
    call_trap_off: u32,  // 16 B
    call_work_off: u32,  // 16 B
    call_ret_off: u32,   // max_ret_lanes * 16 B
    linear_tmp_off: u32, // max_linear_words * 4 B
    subscript_off: u32,  // max_subscript_lanes * 16 B

    views: Vec<Option<SettledView>>,
    values: Vec<Vec<u32>>,       // ValueId -> Vec<v128 local>
    args: Vec<Vec<u32>>,         // Helper arg -> Vec<v128 local>
    loops: Vec<(Vec<u32>, u32)>, // (carried v128 locals, index v128 local)
    loop_ran: HashMap<u32, u32>, // loop ValueId -> ran v128 local
    const_scalars: HashMap<u32, Vec<u32>>,
}

#[allow(clippy::too_many_arguments)]
fn emit_simd_function(
    module: &Module,
    func: &Function,
    safety: &entelechy_ir::proof::FunctionSafety,
    is_entry: bool,
    meta: &mut FnMeta,
    row_inv: Option<&RowInvariantPlan>,
    any_trap: bool,
    shared: &mut Shared,
    helpers: &HashMap<&'static str, u32>,
    vfn_indices: &[Option<u32>],
) -> Body {
    let counts_work = module.counts_work();
    let max_ret_lanes = module
        .functions
        .iter()
        .map(|f| layout::lanes(module, f.result_type()).len())
        .max()
        .unwrap_or(1)
        .max(1);

    let math_a_off = shared.reserve_scratch(16);
    let math_b_off = shared.reserve_scratch(16);
    let call_trap_off = shared.reserve_scratch(16);
    let call_work_off = shared.reserve_scratch(16);
    let call_ret_off = shared.reserve_scratch((max_ret_lanes as u32) * 16);
    let linear_tmp_off = if meta.max_linear_words > 0 {
        shared.reserve_scratch((meta.max_linear_words as u32) * 4)
    } else {
        math_a_off
    };
    let subscript_off = if meta.max_subscript_lanes > 0 {
        shared.reserve_scratch((meta.max_subscript_lanes as u32) * 16)
    } else {
        math_a_off
    };

    let mut const_table_offsets = HashMap::new();
    for (&id, tbl) in &meta.const_tables {
        let off = shared.reserve_rodata((tbl.words.len() as u32) * 4);
        shared.tables.push((off, tbl.words.clone()));
        const_table_offsets.insert(id, off);
    }
    let mut const_array_offsets = HashMap::new();
    for (&id, words) in &meta.const_arrays {
        let off = shared.reserve_rodata((words.len() as u32) * 4);
        shared.tables.push((off, words.clone()));
        const_array_offsets.insert(id, off);
    }

    let num_params = if is_entry {
        6u32
    } else {
        let arg_lanes: usize = func
            .args
            .iter()
            .map(|&ty| layout::lanes(module, ty).len())
            .sum();
        (5 + arg_lanes) as u32
    };

    let mut sfx = Sfx {
        module,
        safety,
        shared,
        helpers,
        vfn_indices,
        types: &meta.types,
        uniform: &meta.uniform,
        mask_bools: &meta.mask_bools,
        global_safe_arith: &meta.global_safe_arith,
        global_safe_div: &meta.global_safe_div,
        stencil_2d: &meta.stencil_2d,
        const_tables: &meta.const_tables,
        const_table_offsets,
        const_array_offsets,
        code: Vec::with_capacity(1024),
        num_params,
        locals: Vec::new(),
        ctx: 0,
        views_ptr: 0,
        params_ptr: 0,
        scratch_ptr: 0,
        active: 0,
        trap: 0,
        work: 0,
        any_trap,
        counts_work,
        predicated: !is_entry,
        is_entry,
        x_cur: 0,
        x_vec: 0,
        y_vec: 0,
        z_vec: 0,
        coord_x: 0,
        coord_y: 0,
        coord_z: 0,
        row_base: 0,
        zero_v: 0,
        ones_v: 0,
        all_ones: 0,
        math_a_off,
        math_b_off,
        call_trap_off,
        call_work_off,
        call_ret_off,
        linear_tmp_off,
        subscript_off,
        views: vec![None; module.manifest.inputs.len()],
        values: vec![Vec::new(); func.slot_count()],
        args: Vec::new(),
        loops: Vec::new(),
        loop_ran: HashMap::new(),
        const_scalars: HashMap::new(),
    };

    // Core constant & state locals.
    sfx.views_ptr = sfx.local(Val::I32);
    sfx.params_ptr = sfx.local(Val::I32);
    sfx.scratch_ptr = sfx.local(Val::I32);
    sfx.zero_v = sfx.local(Val::V128);
    sfx.ones_v = sfx.local(Val::V128);
    sfx.all_ones = sfx.local(Val::V128);
    sfx.active = sfx.local(Val::V128);
    sfx.trap = sfx.local(Val::V128);
    sfx.work = sfx.local(Val::V128);

    // Initialize constant vectors.
    sfx.v128_const_u32x4([0, 0, 0, 0]);
    sfx.local_set(sfx.zero_v);
    sfx.v128_const_u32x4([1, 1, 1, 1]);
    sfx.local_set(sfx.ones_v);
    sfx.v128_const_u32x4([u32::MAX; 4]);
    sfx.local_set(sfx.all_ones);

    // Load ctx.views, ctx.params & ctx.scratch.
    sfx.local_get(sfx.ctx);
    sfx.i32_load(offsets::VIEWS as u32);
    sfx.local_set(sfx.views_ptr);
    sfx.local_get(sfx.ctx);
    sfx.i32_load(offsets::PARAMS as u32);
    sfx.local_set(sfx.params_ptr);
    sfx.local_get(sfx.ctx);
    sfx.i32_load(offsets::SCRATCH as u32);
    sfx.local_set(sfx.scratch_ptr);

    if is_entry {
        // Params: 0=ctx, 1=x0, 2=y, 3=z, 4=count, 5=out0
        let (x0, y, z, count, out0) = (1u32, 2u32, 3u32, 4u32, 5u32);

        // Early return 0 when count < 4.
        sfx.local_get(count);
        sfx.i32_const(4);
        sfx.byte(I32_LT_U);
        sfx.byte(IF);
        sfx.byte(0x40);
        sfx.i32_const(0);
        sfx.byte(RETURN);
        sfx.byte(END);

        // Settle read views once for the entire horizontal scanline.
        let mut sorted_inputs: Vec<u32> = meta.read_inputs.iter().copied().collect();
        sorted_inputs.sort_unstable();
        for input in sorted_inputs {
            let v = sfx.init_settled_view(input, Some((y, z)));
            sfx.views[input as usize] = Some(v);
        }

        // Precompute row coordinates & ramp.
        sfx.x_cur = sfx.local(Val::I32);
        sfx.x_vec = sfx.local(Val::V128);
        sfx.y_vec = sfx.local(Val::V128);
        sfx.z_vec = sfx.local(Val::V128);
        sfx.coord_x = sfx.local(Val::V128);
        sfx.coord_y = sfx.local(Val::V128);
        sfx.coord_z = sfx.local(Val::V128);
        sfx.row_base = sfx.local(Val::I32);
        let ramp = sfx.local(Val::V128);
        let done = sfx.local(Val::I32);
        let limit = sfx.local(Val::I32);
        let out_ptr = sfx.local(Val::I32);

        sfx.v128_const_u32x4([0, 1, 2, 3]);
        sfx.local_set(ramp);

        sfx.local_get(y);
        sfx.simd_op(I32X4_SPLAT);
        sfx.local_set(sfx.y_vec);
        sfx.local_get(sfx.y_vec);
        sfx.simd_op(F32X4_CONVERT_I32X4_U);
        sfx.local_set(sfx.coord_y);

        sfx.local_get(z);
        sfx.simd_op(I32X4_SPLAT);
        sfx.local_set(sfx.z_vec);
        sfx.local_get(sfx.z_vec);
        sfx.simd_op(F32X4_CONVERT_I32X4_U);
        sfx.local_set(sfx.coord_z);

        // row_base = (z * ctx.height + y) * ctx.width
        sfx.local_get(z);
        sfx.local_get(sfx.ctx);
        sfx.i32_load(offsets::HEIGHT as u32);
        sfx.byte(I32_MUL);
        sfx.local_get(y);
        sfx.byte(I32_ADD);
        sfx.local_get(sfx.ctx);
        sfx.i32_load(offsets::WIDTH as u32);
        sfx.byte(I32_MUL);
        sfx.local_set(sfx.row_base);

        // Row-invariant LICM preamble (active = all_ones, trap = zero).
        sfx.local_get(sfx.all_ones);
        sfx.local_set(sfx.active);
        sfx.local_get(sfx.zero_v);
        sfx.local_set(sfx.trap);
        sfx.local_get(sfx.zero_v);
        sfx.local_set(sfx.work);

        if let Some(ri) = row_inv {
            for inst in &func.body {
                if !ri.hoisted.contains(&inst.id.0) {
                    continue;
                }
                if let Some(&(axis, is_int)) = ri.coord_yz.get(&inst.id.0) {
                    let src = match (axis, is_int) {
                        (1, true) => sfx.y_vec,
                        (1, false) => sfx.coord_y,
                        (2, true) => sfx.z_vec,
                        _ => sfx.coord_z,
                    };
                    sfx.values[inst.id.0 as usize] = vec![src];
                } else {
                    sfx.emit_inst(inst);
                }
            }
            if any_trap {
                sfx.local_get(sfx.trap);
                sfx.simd_op(V128_ANY_TRUE);
                sfx.byte(IF);
                sfx.byte(0x40);
                sfx.i32_const(0);
                sfx.byte(RETURN);
                sfx.byte(END);
            }
        }

        // Loop setup: limit = count & !3, done = 0, x_cur = x0, out_ptr = out0.
        sfx.local_get(count);
        sfx.i32_const(!3);
        sfx.byte(I32_AND);
        sfx.local_set(limit);
        sfx.i32_const(0);
        sfx.local_set(done);
        sfx.local_get(x0);
        sfx.local_set(sfx.x_cur);
        sfx.local_get(out0);
        sfx.local_set(out_ptr);

        let total_out_words: usize = func
            .results
            .iter()
            .map(|r| layout::lanes(module, sfx.types[r.0 as usize]).len())
            .sum();

        // Main 4-wide horizontal loop.
        sfx.byte(BLOCK);
        sfx.byte(0x40);
        sfx.byte(LOOP);
        sfx.byte(0x40);
        {
            sfx.local_get(done);
            sfx.local_get(limit);
            sfx.byte(I32_GE_U);
            sfx.byte(BR_IF);
            sfx.uleb(1);

            sfx.local_get(sfx.x_cur);
            sfx.simd_op(I32X4_SPLAT);
            sfx.local_get(ramp);
            sfx.simd_op(I32X4_ADD);
            sfx.local_set(sfx.x_vec);

            sfx.local_get(sfx.x_vec);
            sfx.simd_op(F32X4_CONVERT_I32X4_U);
            sfx.local_set(sfx.coord_x);

            sfx.local_get(sfx.all_ones);
            sfx.local_set(sfx.active);
            if any_trap {
                sfx.local_get(sfx.zero_v);
                sfx.local_set(sfx.trap);
            }
            if counts_work {
                sfx.local_get(sfx.zero_v);
                sfx.local_set(sfx.work);
            }

            for inst in &func.body {
                if row_inv.is_some_and(|ri| ri.hoisted.contains(&inst.id.0)) {
                    continue;
                }
                sfx.emit_inst(inst);
            }

            // Speculative trap check BEFORE committing output or work.
            if any_trap {
                sfx.local_get(sfx.trap);
                sfx.simd_op(V128_ANY_TRUE);
                sfx.byte(IF);
                sfx.byte(0x40);
                sfx.local_get(done);
                sfx.byte(RETURN);
                sfx.byte(END);
            }

            // Work budget check BEFORE committing output.
            if counts_work {
                let threshold =
                    entelechy_ir::WORK_BLOCK.min(module.manifest.budget.wrapping_add(1));
                let max_w = sfx.emit_hmax_u32(sfx.work);
                sfx.local_get(max_w);
                sfx.i32_const(threshold as i32);
                sfx.byte(I32_GE_U);
                sfx.byte(IF);
                sfx.byte(0x40);
                sfx.local_get(done);
                sfx.byte(RETURN);
                sfx.byte(END);

                // Accumulate sum of 4 lane work counts into ctx.left (u64).
                let sum_lo = sfx.local(Val::I32);
                sfx.local_get(sfx.work);
                sfx.simd_op_lane(I32X4_EXTRACT_LANE, 0);
                sfx.local_get(sfx.work);
                sfx.simd_op_lane(I32X4_EXTRACT_LANE, 1);
                sfx.byte(I32_ADD);
                sfx.local_get(sfx.work);
                sfx.simd_op_lane(I32X4_EXTRACT_LANE, 2);
                sfx.byte(I32_ADD);
                sfx.local_get(sfx.work);
                sfx.simd_op_lane(I32X4_EXTRACT_LANE, 3);
                sfx.byte(I32_ADD);
                sfx.local_set(sum_lo);

                sfx.local_get(sfx.ctx);
                sfx.local_get(sfx.ctx);
                sfx.i64_load(offsets::LEFT as u32);
                sfx.local_get(sum_lo);
                sfx.byte(I64_EXTEND_I32_U);
                sfx.byte(I64_ADD);
                sfx.i64_store(offsets::LEFT as u32);
            }

            // Store 4 elements into `out_ptr`!
            let mut out_vecs: Vec<u32> = Vec::with_capacity(total_out_words);
            for &res in &func.results {
                let res_ty = sfx.types[res.0 as usize];
                let lanes = sfx.values[res.0 as usize].clone();
                if res_ty == Type::Bool {
                    out_vecs.push(sfx.as_bool01(res, lanes[0]));
                } else {
                    out_vecs.extend(lanes);
                }
            }
            sfx.emit_store_quad(out_ptr, &out_vecs);

            sfx.local_get(done);
            sfx.i32_const(4);
            sfx.byte(I32_ADD);
            sfx.local_set(done);

            sfx.local_get(sfx.x_cur);
            sfx.i32_const(4);
            sfx.byte(I32_ADD);
            sfx.local_set(sfx.x_cur);

            sfx.local_get(out_ptr);
            sfx.i32_const((total_out_words * 16) as i32);
            sfx.byte(I32_ADD);
            sfx.local_set(out_ptr);

            sfx.byte(BR);
            sfx.uleb(0);
        }
        sfx.byte(END);
        sfx.byte(END);

        sfx.local_get(done);
        sfx.byte(END);
    } else {
        // Helper ABI: 0=ctx, 1=active, 2=trap_ptr, 3=work_ptr, 4=ret_ptr, 5..=arg v128 lanes.
        let (active_p, trap_ptr, work_ptr, ret_ptr) = (1u32, 2u32, 3u32, 4u32);
        sfx.local_get(active_p);
        sfx.local_set(sfx.active);
        sfx.local_get(sfx.zero_v);
        sfx.local_set(sfx.trap);
        if counts_work {
            sfx.local_get(work_ptr);
            sfx.v128_load(0);
            sfx.local_set(sfx.work);
        } else {
            sfx.local_get(sfx.zero_v);
            sfx.local_set(sfx.work);
        }

        let mut cursor = 5u32;
        for &arg_ty in &func.args {
            let n = layout::lanes(module, arg_ty).len() as u32;
            sfx.args.push((cursor..cursor + n).collect());
            cursor += n;
        }

        let mut sorted_inputs: Vec<u32> = meta.read_inputs.iter().copied().collect();
        sorted_inputs.sort_unstable();
        for input in sorted_inputs {
            let v = sfx.init_settled_view(input, None);
            sfx.views[input as usize] = Some(v);
        }

        sfx.emit_block(&func.body);

        // Merge trap back into caller's trap_ptr.
        if any_trap {
            sfx.local_get(trap_ptr);
            sfx.local_get(trap_ptr);
            sfx.v128_load(0);
            sfx.local_get(sfx.trap);
            sfx.simd_op(V128_OR);
            sfx.v128_store(0);
        }
        if counts_work {
            sfx.local_get(work_ptr);
            sfx.local_get(sfx.work);
            sfx.v128_store(0);
        }

        // Write result v128 lanes to `ret_ptr`.
        let mut off = 0u32;
        for &res in &func.results {
            let res_ty = sfx.types[res.0 as usize];
            let lanes = sfx.values[res.0 as usize].clone();
            for (k, v) in lanes.into_iter().enumerate() {
                let stored = if res_ty == Type::Bool && k == 0 {
                    sfx.as_bool01(res, v)
                } else {
                    v
                };
                sfx.local_get(ret_ptr);
                sfx.local_get(stored);
                sfx.v128_store(off);
                off += 16;
            }
        }
        sfx.byte(END);
    }

    Body {
        locals: sfx.locals,
        code: sfx.code,
    }
}

impl Sfx<'_> {
    // -------------------------------------------------------------------------
    // Low-level WASM & v128 Encoding Helpers
    // -------------------------------------------------------------------------

    #[inline]
    fn byte(&mut self, b: u8) {
        self.code.push(b);
    }

    #[inline]
    fn uleb(&mut self, v: u32) {
        unsigned(&mut self.code, u64::from(v));
    }

    #[inline]
    fn sleb(&mut self, v: i32) {
        signed(&mut self.code, i64::from(v));
    }

    #[inline]
    fn local(&mut self, ty: Val) -> u32 {
        let idx = self.num_params + self.locals.len() as u32;
        self.locals.push(ty);
        idx
    }

    #[inline]
    fn local_get(&mut self, idx: u32) {
        self.byte(LOCAL_GET);
        self.uleb(idx);
    }

    #[inline]
    fn local_set(&mut self, idx: u32) {
        self.byte(LOCAL_SET);
        self.uleb(idx);
    }

    #[inline]
    fn i32_const(&mut self, v: i32) {
        self.byte(I32_CONST);
        self.sleb(v);
    }

    #[inline]
    fn i32_load(&mut self, offset: u32) {
        self.byte(I32_LOAD);
        self.uleb(2);
        self.uleb(offset);
    }

    #[inline]
    fn i32_store(&mut self, offset: u32) {
        self.byte(I32_STORE);
        self.uleb(2);
        self.uleb(offset);
    }

    #[inline]
    fn i64_load(&mut self, offset: u32) {
        self.byte(I64_LOAD);
        self.uleb(3);
        self.uleb(offset);
    }

    #[inline]
    fn i64_store(&mut self, offset: u32) {
        self.byte(I64_STORE);
        self.uleb(3);
        self.uleb(offset);
    }

    #[inline]
    fn simd_op(&mut self, op: u32) {
        self.byte(SIMD_PREFIX);
        self.uleb(op);
    }

    #[inline]
    fn simd_op_lane(&mut self, op: u32, lane: u8) {
        self.byte(SIMD_PREFIX);
        self.uleb(op);
        self.byte(lane);
    }

    #[inline]
    fn v128_load(&mut self, offset: u32) {
        self.simd_op(V128_LOAD);
        self.uleb(2); // 4-byte alignment (safe for all Field & frame pointers)
        self.uleb(offset);
    }

    #[inline]
    fn v128_load_align0(&mut self, op: u32, offset: u32) {
        self.simd_op(op);
        self.uleb(0);
        self.uleb(offset);
    }

    #[inline]
    fn v128_store(&mut self, offset: u32) {
        self.simd_op(V128_STORE);
        self.uleb(2);
        self.uleb(offset);
    }

    fn v128_const_u32x4(&mut self, words: [u32; 4]) {
        self.simd_op(V128_CONST);
        for w in words {
            self.code.extend_from_slice(&w.to_le_bytes());
        }
    }

    fn v128_splat_const(&mut self, word: u32) -> u32 {
        let dst = self.local(Val::V128);
        self.v128_const_u32x4([word; 4]);
        self.local_set(dst);
        dst
    }

    fn shuffle(&mut self, a: u32, b: u32, lanes: [u8; 16]) -> u32 {
        let dst = self.local(Val::V128);
        self.local_get(a);
        self.local_get(b);
        self.simd_op(I8X16_SHUFFLE);
        self.code.extend_from_slice(&lanes);
        self.local_set(dst);
        dst
    }

    fn v_un(&mut self, a: u32, op: u32) -> u32 {
        let dst = self.local(Val::V128);
        self.local_get(a);
        self.simd_op(op);
        self.local_set(dst);
        dst
    }

    fn v_bin(&mut self, a: u32, b: u32, op: u32) -> u32 {
        let dst = self.local(Val::V128);
        self.local_get(a);
        self.local_get(b);
        self.simd_op(op);
        self.local_set(dst);
        dst
    }

    /// `(true_v & mask) | (false_v & ~mask)` via single `v128.bitselect`.
    fn v_bitselect(&mut self, true_v: u32, false_v: u32, mask: u32) -> u32 {
        let dst = self.local(Val::V128);
        self.local_get(true_v);
        self.local_get(false_v);
        self.local_get(mask);
        self.simd_op(V128_BITSELECT);
        self.local_set(dst);
        dst
    }

    /// Address of an immutable rodata table in the `"frame"` global.
    fn push_frame_addr(&mut self, offset: u32) {
        self.byte(GLOBAL_GET);
        self.uleb(0);
        if offset != 0 {
            self.i32_const(offset as i32);
            self.byte(I32_ADD);
        }
    }

    /// Address of a per-thread mutable scratch slot in `ctx.scratch`.
    fn push_scratch_addr(&mut self, offset: u32) {
        self.local_get(self.scratch_ptr);
        if offset != 0 {
            self.i32_const(offset as i32);
            self.byte(I32_ADD);
        }
    }

    fn helper_call(&mut self, name: &'static str, args: &[Val], result: Option<Val>) {
        let idx = *self.helpers.get(name).expect("registered helper");
        let sig = self.shared.type_index(Signature {
            params: args.to_vec(),
            results: result.into_iter().collect(),
        });
        self.i32_const(idx as i32);
        self.byte(CALL_INDIRECT);
        self.uleb(sig);
        self.uleb(0);
    }

    /// Converts a `Bool` value into a raw `0xFFFF_FFFF / 0x0000_0000` vector mask.
    fn as_mask(&mut self, id: ValueId, v: u32) -> u32 {
        if self.mask_bools[id.0 as usize] {
            v
        } else {
            self.v_bin(v, self.zero_v, I32X4_NE)
        }
    }

    /// Converts a `Bool` value into canonical `0 / 1` integer words.
    fn as_bool01(&mut self, id: ValueId, v: u32) -> u32 {
        if self.mask_bools[id.0 as usize] {
            self.v_bin(v, self.ones_v, V128_AND)
        } else {
            v
        }
    }

    fn record_trap(&mut self, ovf_mask: u32) {
        if !self.any_trap {
            return;
        }
        let gated = if self.predicated {
            self.v_bin(ovf_mask, self.active, V128_AND)
        } else {
            ovf_mask
        };
        let next = self.v_bin(self.trap, gated, V128_OR);
        self.local_get(next);
        self.local_set(self.trap);
    }

    fn emit_hmax_u32(&mut self, v: u32) -> u32 {
        let shuf1 = self.shuffle(v, v, [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7]);
        let m1 = self.v_bin(v, shuf1, I32X4_MAX_U);
        let shuf2 = self.shuffle(
            m1,
            m1,
            [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11],
        );
        let m2 = self.v_bin(m1, shuf2, I32X4_MAX_U);
        let res = self.local(Val::I32);
        self.local_get(m2);
        self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
        self.local_set(res);
        res
    }

    // -------------------------------------------------------------------------
    // Settled View Initialization
    // -------------------------------------------------------------------------

    fn init_settled_view(&mut self, input: u32, yz: Option<(u32, u32)>) -> SettledView {
        let base = self.local(Val::I32);
        self.local_get(self.views_ptr);
        let off = (offsets::VIEW_SIZE * i64::from(input)) as i32;
        if off != 0 {
            self.i32_const(off);
            self.byte(I32_ADD);
        }
        self.local_set(base);

        let load_field = |s: &mut Self, foff: i32| -> u32 {
            let l = s.local(Val::I32);
            s.local_get(base);
            s.i32_load(foff as u32);
            s.local_set(l);
            l
        };

        let words = load_field(self, offsets::VIEW_WORDS);
        let element = load_field(self, offsets::VIEW_BYTES);
        let width = load_field(self, offsets::VIEW_WIDTH);
        let height = load_field(self, offsets::VIEW_HEIGHT);
        let depth = load_field(self, offsets::VIEW_DEPTH);
        let count = load_field(self, offsets::VIEW_COUNT);

        let sub1 = |s: &mut Self, x: u32| -> u32 {
            let l = s.local(Val::I32);
            s.local_get(x);
            s.i32_const(1);
            s.byte(I32_SUB);
            s.local_set(l);
            l
        };

        let last_x = sub1(self, width);
        let last_y = sub1(self, height);
        let last_z = sub1(self, depth);
        let last_elem = sub1(self, count);
        let row = self.local(Val::I32);

        if let Some((y, z)) = yz {
            let cy = self.emit_umin_i32(y, last_y);
            let cz = self.emit_umin_i32(z, last_z);
            self.local_get(cz);
            self.local_get(height);
            self.byte(I32_MUL);
            self.local_get(cy);
            self.byte(I32_ADD);
            self.local_get(width);
            self.byte(I32_MUL);
            self.local_set(row);
        } else {
            self.i32_const(0);
            self.local_set(row);
        }

        SettledView {
            words,
            element,
            width,
            height,
            last_x,
            last_y,
            last_z,
            last_elem,
            row,
        }
    }

    fn emit_umin_i32(&mut self, a: u32, b: u32) -> u32 {
        let dst = self.local(Val::I32);
        self.local_get(a);
        self.local_get(b);
        self.local_get(a);
        self.local_get(b);
        self.byte(I32_LT_U);
        self.byte(SELECT);
        self.local_set(dst);
        dst
    }

    // -------------------------------------------------------------------------
    // Quad Store (4x4 / 2x2 Shuffle Transpose + v128.store)
    // -------------------------------------------------------------------------

    fn emit_store_quad(&mut self, out_ptr: u32, vecs: &[u32]) {
        match vecs.len() {
            0 => {}
            1 => {
                self.local_get(out_ptr);
                self.local_get(vecs[0]);
                self.v128_store(0);
            }
            2 => {
                // [x0,y0,x1,y1] and [x2,y2,x3,y3]
                let q0 = self.shuffle(
                    vecs[0],
                    vecs[1],
                    [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
                );
                let q1 = self.shuffle(
                    vecs[0],
                    vecs[1],
                    [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
                );
                self.local_get(out_ptr);
                self.local_get(q0);
                self.v128_store(0);
                self.local_get(out_ptr);
                self.local_get(q1);
                self.v128_store(16);
            }
            4 => {
                // 4x4 transpose: (r,g,b,a) SoA -> 4 AoS Vec4 pixels!
                let t0 = self.shuffle(
                    vecs[0],
                    vecs[1],
                    [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
                );
                let t1 = self.shuffle(
                    vecs[0],
                    vecs[1],
                    [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
                );
                let t2 = self.shuffle(
                    vecs[2],
                    vecs[3],
                    [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
                );
                let t3 = self.shuffle(
                    vecs[2],
                    vecs[3],
                    [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
                );
                let p0 = self.shuffle(
                    t0,
                    t2,
                    [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
                );
                let p1 = self.shuffle(
                    t0,
                    t2,
                    [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31],
                );
                let p2 = self.shuffle(
                    t1,
                    t3,
                    [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
                );
                let p3 = self.shuffle(
                    t1,
                    t3,
                    [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31],
                );
                for (i, p) in [p0, p1, p2, p3].into_iter().enumerate() {
                    self.local_get(out_ptr);
                    self.local_get(p);
                    self.v128_store((i * 16) as u32);
                }
            }
            n => {
                let stride = (n * 4) as u32;
                for lane in 0..4u8 {
                    let base_off = u32::from(lane) * stride;
                    for (k, &v) in vecs.iter().enumerate() {
                        self.local_get(out_ptr);
                        self.local_get(v);
                        self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                        self.i32_store(base_off + (k * 4) as u32);
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Block & Instruction Lowering
    // -------------------------------------------------------------------------

    fn emit_block(&mut self, body: &[Instruction]) {
        for inst in body {
            self.emit_inst(inst);
        }
    }

    fn emit_inst(&mut self, inst: &Instruction) {
        let id = inst.id;
        let ty = inst.ty;
        let vals = match &inst.op {
            Op::Const(value) => {
                let words = value.words();
                self.const_scalars.insert(id.0, words.clone());
                if ty == Type::Bool && self.mask_bools[id.0 as usize] {
                    let m = if words[0] != 0 { u32::MAX } else { 0 };
                    vec![self.v128_splat_const(m)]
                } else {
                    words
                        .into_iter()
                        .map(|w| self.v128_splat_const(w))
                        .collect()
                }
            }
            Op::Param(index) => {
                let mut offset = 0u32;
                for p in &self.module.manifest.params[..*index as usize] {
                    offset += layout::lanes(self.module, p.ty).len() as u32 * 4;
                }
                let n = layout::lanes(self.module, ty).len();
                let mut out = Vec::with_capacity(n);
                for k in 0..n {
                    let v = self.local(Val::V128);
                    self.local_get(self.params_ptr);
                    self.v128_load_align0(V128_LOAD32_SPLAT, offset + (k * 4) as u32);
                    self.local_set(v);
                    if ty == Type::Bool && k == 0 && self.mask_bools[id.0 as usize] {
                        out.push(self.v_bin(v, self.zero_v, I32X4_NE));
                    } else {
                        out.push(v);
                    }
                }
                out
            }
            Op::Arg(index) => {
                let raw = self.args[*index as usize].clone();
                if ty == Type::Bool && self.mask_bools[id.0 as usize] {
                    vec![self.v_bin(raw[0], self.zero_v, I32X4_NE)]
                } else {
                    raw
                }
            }
            Op::Coord => {
                if ty == Type::Vec3 {
                    vec![self.coord_x, self.coord_y, self.coord_z]
                } else {
                    vec![self.coord_x, self.coord_y]
                }
            }
            Op::Domain => {
                let load_u32_v = |s: &mut Self, off: i32| -> u32 {
                    let v = s.local(Val::V128);
                    s.local_get(s.ctx);
                    s.v128_load_align0(V128_LOAD32_SPLAT, off as u32);
                    s.local_set(v);
                    v
                };
                let w = load_u32_v(self, offsets::WIDTH);
                match ty {
                    Type::Int => vec![w],
                    Type::Vec2 => {
                        let h = load_u32_v(self, offsets::HEIGHT);
                        vec![
                            self.v_un(w, F32X4_CONVERT_I32X4_U),
                            self.v_un(h, F32X4_CONVERT_I32X4_U),
                        ]
                    }
                    _ => {
                        let h = load_u32_v(self, offsets::HEIGHT);
                        let d = load_u32_v(self, offsets::DEPTH);
                        vec![
                            self.v_un(w, F32X4_CONVERT_I32X4_U),
                            self.v_un(h, F32X4_CONVERT_I32X4_U),
                            self.v_un(d, F32X4_CONVERT_I32X4_U),
                        ]
                    }
                }
            }
            Op::Element => {
                let rb = self.local(Val::V128);
                self.local_get(self.row_base);
                self.simd_op(I32X4_SPLAT);
                self.local_set(rb);
                vec![self.v_bin(rb, self.x_vec, I32X4_ADD)]
            }
            Op::Time => vec![self.splat_ctx_u32(offsets::TIME)],
            Op::Rate => vec![self.splat_ctx_u32(offsets::RATE)],
            Op::Queued => vec![self.splat_ctx_u32(offsets::QUEUED)],
            Op::Scale => vec![self.splat_ctx_u32(offsets::SCALE)],
            Op::Pads => vec![self.splat_ctx_u32(offsets::PADS)],
            Op::Pointer => vec![
                self.splat_ctx_u32(offsets::POINTER),
                self.splat_ctx_u32(offsets::POINTER + 4),
            ],
            Op::Wheel => vec![
                self.splat_ctx_u32(offsets::WHEEL),
                self.splat_ctx_u32(offsets::WHEEL + 4),
            ],
            Op::Window => vec![
                self.splat_ctx_u32(offsets::WINDOW),
                self.splat_ctx_u32(offsets::WINDOW + 4),
            ],
            Op::PointerDown => {
                let res = self.local(Val::I32);
                self.local_get(self.ctx);
                self.i32_const(0);
                self.helper_call(
                    "entelechy_jit_button",
                    &[Val::I32, Val::I32],
                    Some(Val::I32),
                );
                self.local_set(res);
                let v = self.local(Val::V128);
                self.local_get(res);
                self.simd_op(I32X4_SPLAT);
                self.local_set(v);
                if self.mask_bools[id.0 as usize] {
                    vec![self.v_bin(v, self.zero_v, I32X4_NE)]
                } else {
                    vec![v]
                }
            }
            Op::Key(code) | Op::Button(code) | Op::Typed(code) => {
                let name = match inst.op {
                    Op::Key(_) => "entelechy_jit_key",
                    Op::Button(_) => "entelechy_jit_button",
                    _ => "entelechy_jit_typed",
                };
                let c_v = self.values[code.0 as usize][0];
                let out_v = self.local(Val::V128);
                if self.uniform[code.0 as usize] {
                    self.local_get(self.ctx);
                    self.local_get(c_v);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
                    self.helper_call(name, &[Val::I32, Val::I32], Some(Val::I32));
                    self.simd_op(I32X4_SPLAT);
                    self.local_set(out_v);
                } else {
                    self.local_get(self.zero_v);
                    self.local_set(out_v);
                    for lane in 0..4u8 {
                        self.local_get(out_v);
                        self.local_get(self.ctx);
                        self.local_get(c_v);
                        self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                        self.helper_call(name, &[Val::I32, Val::I32], Some(Val::I32));
                        self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                        self.local_set(out_v);
                    }
                }
                if ty == Type::Bool && self.mask_bools[id.0 as usize] {
                    vec![self.v_bin(out_v, self.zero_v, I32X4_NE)]
                } else {
                    vec![out_v]
                }
            }
            Op::Stick(pad) => self.emit_stick(*pad),
            Op::Count(input) => {
                let view_ptr = self.local(Val::I32);
                self.local_get(self.views_ptr);
                self.i32_const((offsets::VIEW_SIZE * i64::from(*input)) as i32);
                self.byte(I32_ADD);
                self.local_set(view_ptr);
                let v = self.local(Val::V128);
                self.local_get(view_ptr);
                self.v128_load_align0(V128_LOAD32_SPLAT, offsets::VIEW_COUNT as u32);
                self.local_set(v);
                vec![v]
            }
            Op::Size(input) => {
                let view_ptr = self.local(Val::I32);
                self.local_get(self.views_ptr);
                self.i32_const((offsets::VIEW_SIZE * i64::from(*input)) as i32);
                self.byte(I32_ADD);
                self.local_set(view_ptr);
                let load_u = |s: &mut Self, off: i32| -> u32 {
                    let v = s.local(Val::V128);
                    s.local_get(view_ptr);
                    s.v128_load_align0(V128_LOAD32_SPLAT, off as u32);
                    s.local_set(v);
                    v
                };
                let w = load_u(self, offsets::VIEW_WIDTH);
                match ty {
                    Type::Int => vec![w],
                    Type::IVec2 => {
                        let h = load_u(self, offsets::VIEW_HEIGHT);
                        vec![w, h]
                    }
                    Type::IVec3 => {
                        let h = load_u(self, offsets::VIEW_HEIGHT);
                        let d = load_u(self, offsets::VIEW_DEPTH);
                        vec![w, h, d]
                    }
                    Type::Vec2 => {
                        let h = load_u(self, offsets::VIEW_HEIGHT);
                        vec![
                            self.v_un(w, F32X4_CONVERT_I32X4_U),
                            self.v_un(h, F32X4_CONVERT_I32X4_U),
                        ]
                    }
                    _ => {
                        let h = load_u(self, offsets::VIEW_HEIGHT);
                        let d = load_u(self, offsets::VIEW_DEPTH);
                        vec![
                            self.v_un(w, F32X4_CONVERT_I32X4_U),
                            self.v_un(h, F32X4_CONVERT_I32X4_U),
                            self.v_un(d, F32X4_CONVERT_I32X4_U),
                        ]
                    }
                }
            }
            Op::Carried => self.loops.last().expect("carried in loop").0.clone(),
            Op::Index => vec![self.loops.last().expect("index in loop").1],
            Op::Spend(loop_id) => {
                if let Some(&ran) = self.loop_ran.get(&loop_id.0) {
                    if self.counts_work {
                        let next_w = self.v_bin(self.work, ran, I32X4_ADD);
                        self.local_get(next_w);
                        self.local_set(self.work);
                    }
                    vec![ran]
                } else {
                    vec![self.zero_v]
                }
            }
            Op::Look => {
                if !self.counts_work {
                    vec![self.zero_v]
                } else {
                    let threshold =
                        entelechy_ir::WORK_BLOCK.min(self.module.manifest.budget.wrapping_add(1));
                    let th_v = self.v128_splat_const(threshold);
                    let hit = self.v_bin(self.work, th_v, I32X4_GE_U);
                    self.record_trap(hit);
                    if self.mask_bools[id.0 as usize] {
                        vec![hit]
                    } else {
                        vec![self.v_bin(hit, self.ones_v, V128_AND)]
                    }
                }
            }
            Op::Each { count, body } => self.emit_each(ty, *count, body),
            Op::Construct(parts) => {
                let float_vec = ty.components().is_some();
                let mut out = Vec::new();
                for &p in parts {
                    let pty = self.types[p.0 as usize];
                    let pv = self.values[p.0 as usize].clone();
                    if float_vec && pty != Type::Float {
                        let v0 = if pty == Type::Bool {
                            self.as_bool01(p, pv[0])
                        } else {
                            pv[0]
                        };
                        out.push(self.v_un(v0, F32X4_CONVERT_I32X4_S));
                    } else if pty == Type::Bool {
                        out.push(self.as_bool01(p, pv[0]));
                    } else {
                        out.extend(pv);
                    }
                }
                out
            }
            Op::Extract(source, field) => {
                let src_ty = self.types[source.0 as usize];
                let n = layout::lanes(self.module, ty).len();
                let off_lanes = match src_ty {
                    Type::Struct(si) => field_offset(self.module, si, *field as usize),
                    _ => (*field as usize) * n,
                };
                let slice = self.values[source.0 as usize][off_lanes..off_lanes + n].to_vec();
                if ty == Type::Bool && self.mask_bools[id.0 as usize] {
                    vec![self.v_bin(slice[0], self.zero_v, I32X4_NE)]
                } else {
                    slice
                }
            }
            Op::Subscript(array, index) => self.emit_subscript(ty, *array, *index, id),
            Op::Unary(op, a) => self.emit_unary(id, ty, *op, *a),
            Op::Binary(op, a, b) => self.emit_binary(id, ty, *op, *a, *b),
            Op::Intrinsic(intrinsic, args) => self.emit_intrinsic(id, ty, *intrinsic, args),
            Op::Sample(input) => self.emit_sample(id, ty, *input),
            Op::At(input, address) => self.emit_at(id, ty, *input, *address),
            Op::Part { input, at, path } => self.emit_part(id, ty, *input, *at, path),
            Op::AtLinear(input, position) => self.emit_at_linear(ty, *input, *position),
            Op::Call(callee, args) => self.emit_call(id, ty, *callee as usize, args),
            Op::If {
                condition,
                then,
                otherwise,
            } => self.emit_if(id, ty, *condition, then, otherwise),
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => self.emit_match(id, ty, *scrutinee, arms, otherwise),
            Op::Loop {
                count,
                bound,
                init,
                body,
                until,
            } => self.emit_loop(id, *count, *bound, *init, body, until.as_ref()),
            _ => unreachable!("ineligible op filtered out"),
        };
        self.values[id.0 as usize] = vals;
    }

    fn splat_ctx_u32(&mut self, offset: i32) -> u32 {
        let v = self.local(Val::V128);
        self.local_get(self.ctx);
        self.v128_load_align0(V128_LOAD32_SPLAT, offset as u32);
        self.local_set(v);
        v
    }

    fn emit_stick(&mut self, pad: ValueId) -> Vec<u32> {
        let p_v = self.values[pad.0 as usize][0];
        let x_out = self.local(Val::V128);
        let y_out = self.local(Val::V128);
        self.local_get(self.zero_v);
        self.local_set(x_out);
        self.local_get(self.zero_v);
        self.local_set(y_out);

        let load_one = |s: &mut Self, p_scalar: u32| -> (u32, u32) {
            let rx = s.local(Val::I32);
            let ry = s.local(Val::I32);
            s.i32_const(0);
            s.local_set(rx);
            s.i32_const(0);
            s.local_set(ry);
            s.local_get(p_scalar);
            s.i32_const(3);
            s.byte(I32_LT_U);
            s.byte(IF);
            s.byte(0x40);
            let addr = s.local(Val::I32);
            s.local_get(s.ctx);
            s.local_get(p_scalar);
            s.i32_const(3);
            s.byte(I32_SHL);
            s.byte(I32_ADD);
            s.local_set(addr);
            s.local_get(addr);
            s.i32_load(offsets::STICKS as u32);
            s.local_set(rx);
            s.local_get(addr);
            s.i32_load((offsets::STICKS + 4) as u32);
            s.local_set(ry);
            s.byte(END);
            (rx, ry)
        };

        if self.uniform[pad.0 as usize] {
            let p_s = self.local(Val::I32);
            self.local_get(p_v);
            self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
            self.local_set(p_s);
            let (rx, ry) = load_one(self, p_s);
            self.local_get(rx);
            self.simd_op(I32X4_SPLAT);
            self.local_set(x_out);
            self.local_get(ry);
            self.simd_op(I32X4_SPLAT);
            self.local_set(y_out);
        } else {
            let p_s = self.local(Val::I32);
            for lane in 0..4u8 {
                self.local_get(p_v);
                self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                self.local_set(p_s);
                let (rx, ry) = load_one(self, p_s);
                self.local_get(x_out);
                self.local_get(rx);
                self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                self.local_set(x_out);
                self.local_get(y_out);
                self.local_get(ry);
                self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                self.local_set(y_out);
            }
        }
        vec![x_out, y_out]
    }

    // -------------------------------------------------------------------------
    // Unary, Binary & Intrinsics
    // -------------------------------------------------------------------------

    fn emit_unary(&mut self, id: ValueId, ty: Type, op: UnaryOp, a: ValueId) -> Vec<u32> {
        let av = self.values[a.0 as usize].clone();
        match op {
            UnaryOp::Neg => {
                if ty.is_int_kind() {
                    let safe = self.safety.no_overflow_int.contains(&id)
                        || self.global_safe_arith.contains(&id.0);
                    let min_v = (!safe).then(|| self.v128_splat_const(i32::MIN as u32));
                    av.into_iter()
                        .map(|v| {
                            if let Some(mv) = min_v {
                                let ovf = self.v_bin(v, mv, I32X4_EQ);
                                self.record_trap(ovf);
                            }
                            self.v_un(v, I32X4_NEG)
                        })
                        .collect()
                } else {
                    av.into_iter().map(|v| self.v_un(v, F32X4_NEG)).collect()
                }
            }
            UnaryOp::Not => {
                if ty == Type::Bool {
                    let m = self.as_mask(a, av[0]);
                    let inv = self.v_un(m, V128_NOT);
                    if self.mask_bools[id.0 as usize] {
                        vec![inv]
                    } else {
                        vec![self.v_bin(inv, self.ones_v, V128_AND)]
                    }
                } else {
                    av.into_iter().map(|v| self.v_un(v, V128_NOT)).collect()
                }
            }
        }
    }

    fn emit_binary(
        &mut self,
        id: ValueId,
        ty: Type,
        op: BinaryOp,
        a: ValueId,
        b: ValueId,
    ) -> Vec<u32> {
        let ta = self.types[a.0 as usize];
        let wa = self.values[a.0 as usize].clone();
        let wb = self.values[b.0 as usize].clone();
        let n = wa.len().max(wb.len());
        let get_a = |k: usize| if wa.len() == 1 { wa[0] } else { wa[k] };
        let get_b = |k: usize| if wb.len() == 1 { wb[0] } else { wb[k] };

        let int_like = ta.is_int_kind();

        match op {
            BinaryOp::Add if int_like => {
                let safe = self.safety.no_overflow_int.contains(&id)
                    || self.global_safe_arith.contains(&id.0);
                (0..n)
                    .map(|k| {
                        let (x, y) = (get_a(k), get_b(k));
                        let r = self.v_bin(x, y, I32X4_ADD);
                        if !safe {
                            let xr = self.v_bin(x, r, V128_XOR);
                            let yr = self.v_bin(y, r, V128_XOR);
                            let both = self.v_bin(xr, yr, V128_AND);
                            let ovf = self.v_bin(both, self.zero_v, I32X4_LT_S);
                            self.record_trap(ovf);
                        }
                        r
                    })
                    .collect()
            }
            BinaryOp::Sub if int_like => {
                let safe = self.safety.no_overflow_int.contains(&id)
                    || self.global_safe_arith.contains(&id.0);
                (0..n)
                    .map(|k| {
                        let (x, y) = (get_a(k), get_b(k));
                        let r = self.v_bin(x, y, I32X4_SUB);
                        if !safe {
                            let xy = self.v_bin(x, y, V128_XOR);
                            let xr = self.v_bin(x, r, V128_XOR);
                            let both = self.v_bin(xy, xr, V128_AND);
                            let ovf = self.v_bin(both, self.zero_v, I32X4_LT_S);
                            self.record_trap(ovf);
                        }
                        r
                    })
                    .collect()
            }
            BinaryOp::Mul if int_like => {
                let safe = self.safety.no_overflow_int.contains(&id)
                    || self.global_safe_arith.contains(&id.0);
                (0..n)
                    .map(|k| {
                        let (x, y) = (get_a(k), get_b(k));
                        if safe {
                            self.v_bin(x, y, I32X4_MUL)
                        } else {
                            let lo64 = self.v_bin(x, y, I64X2_EXTMUL_LOW_I32X4_S);
                            let hi64 = self.v_bin(x, y, I64X2_EXTMUL_HIGH_I32X4_S);
                            let prod32 = self.shuffle(
                                lo64,
                                hi64,
                                [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27],
                            );
                            let hi32 = self.shuffle(
                                lo64,
                                hi64,
                                [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31],
                            );
                            let sign32 = self.v_shift_imm(prod32, 31, I32X4_SHR_S);
                            let ovf = self.v_bin(hi32, sign32, I32X4_NE);
                            self.record_trap(ovf);
                            prod32
                        }
                    })
                    .collect()
            }
            BinaryOp::Div | BinaryOp::Rem if int_like => {
                let is_rem = op == BinaryOp::Rem;
                let const_d = self
                    .const_scalars
                    .get(&b.0)
                    .and_then(|w| (w.len() == 1).then_some(w[0] as i32));
                if let Some(d) = const_d
                    && let Some(magic) = signed_div_magic(d)
                {
                    return (0..n)
                        .map(|k| self.emit_const_sdiv(get_a(k), d, magic, is_rem))
                        .collect();
                }
                let trap_elided =
                    self.safety.safe_div_rem.contains(&id) || self.global_safe_div.contains(&id.0);
                let hw_safe = self.global_safe_div.contains(&id.0)
                    || (!self.predicated && self.safety.safe_div_rem.contains(&id));
                let min_v = (!hw_safe).then(|| self.v128_splat_const(i32::MIN as u32));
                (0..n)
                    .map(|k| {
                        let (x, y) = (get_a(k), get_b(k));
                        let safe_y = if hw_safe {
                            y
                        } else {
                            let is_zero = self.v_bin(y, self.zero_v, I32X4_EQ);
                            let is_min = self.v_bin(x, min_v.unwrap(), I32X4_EQ);
                            let is_m1 = self.v_bin(y, self.all_ones, I32X4_EQ);
                            let is_ovf = self.v_bin(is_min, is_m1, V128_AND);
                            let bad = self.v_bin(is_zero, is_ovf, V128_OR);
                            if !trap_elided {
                                self.record_trap(bad);
                            }
                            self.v_bitselect(self.ones_v, y, bad)
                        };
                        let res = self.local(Val::V128);
                        self.local_get(self.zero_v);
                        self.local_set(res);
                        let scalar_op = if is_rem { I32_REM_S } else { I32_DIV_S };
                        for lane in 0..4u8 {
                            self.local_get(res);
                            self.local_get(x);
                            self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                            self.local_get(safe_y);
                            self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                            self.byte(scalar_op);
                            self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                            self.local_set(res);
                        }
                        res
                    })
                    .collect()
            }
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                let sop = match op {
                    BinaryOp::Add => F32X4_ADD,
                    BinaryOp::Sub => F32X4_SUB,
                    BinaryOp::Mul => F32X4_MUL,
                    _ => F32X4_DIV,
                };
                (0..n)
                    .map(|k| self.v_bin(get_a(k), get_b(k), sop))
                    .collect()
            }
            BinaryOp::Rem => (0..n)
                .map(|k| {
                    self.emit_math2_f32(
                        get_a(k),
                        get_b(k),
                        self.uniform[a.0 as usize] && self.uniform[b.0 as usize],
                        "entelechy_jit_fmodf",
                        "entelechy_jit_fmod4f",
                    )
                })
                .collect(),
            BinaryOp::And
            | BinaryOp::Or
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor => {
                let sop = match op {
                    BinaryOp::And | BinaryOp::BitAnd => V128_AND,
                    BinaryOp::Or | BinaryOp::BitOr => V128_OR,
                    _ => V128_XOR,
                };
                if ty == Type::Bool {
                    if self.mask_bools[id.0 as usize] {
                        let ma = self.as_mask(a, wa[0]);
                        let mb = self.as_mask(b, wb[0]);
                        vec![self.v_bin(ma, mb, sop)]
                    } else {
                        let ba = self.as_bool01(a, wa[0]);
                        let bb = self.as_bool01(b, wb[0]);
                        vec![self.v_bin(ba, bb, sop)]
                    }
                } else {
                    (0..n)
                        .map(|k| self.v_bin(get_a(k), get_b(k), sop))
                        .collect()
                }
            }
            BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Ushr => {
                let (vop, sop) = match op {
                    BinaryOp::Shl => (I32X4_SHL, I32_SHL),
                    BinaryOp::Shr => (I32X4_SHR_S, I32_SHR_S),
                    _ => (I32X4_SHR_U, I32_SHR_U),
                };
                let unif_b = self.uniform[b.0 as usize];
                (0..n)
                    .map(|k| {
                        let (x, y) = (get_a(k), get_b(k));
                        if unif_b {
                            let dst = self.local(Val::V128);
                            self.local_get(x);
                            self.local_get(y);
                            self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
                            self.simd_op(vop);
                            self.local_set(dst);
                            dst
                        } else {
                            let dst = self.local(Val::V128);
                            self.local_get(self.zero_v);
                            self.local_set(dst);
                            for lane in 0..4u8 {
                                self.local_get(dst);
                                self.local_get(x);
                                self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                                self.local_get(y);
                                self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                                self.byte(sop);
                                self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                                self.local_set(dst);
                            }
                            dst
                        }
                    })
                    .collect()
            }
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
                let sop = if int_like {
                    match op {
                        BinaryOp::Less => I32X4_LT_S,
                        BinaryOp::LessEqual => I32X4_LE_S,
                        BinaryOp::Greater => I32X4_GT_S,
                        _ => I32X4_GE_S,
                    }
                } else {
                    match op {
                        BinaryOp::Less => F32X4_LT,
                        BinaryOp::LessEqual => F32X4_LE,
                        BinaryOp::Greater => F32X4_GT,
                        _ => F32X4_GE,
                    }
                };
                let m = self.v_bin(wa[0], wb[0], sop);
                if self.mask_bools[id.0 as usize] {
                    vec![m]
                } else {
                    vec![self.v_bin(m, self.ones_v, V128_AND)]
                }
            }
            BinaryOp::Equal | BinaryOp::NotEqual => {
                let is_eq = op == BinaryOp::Equal;
                let lanes = layout::lanes(self.module, ta);
                let mut acc: Option<u32> = None;
                for (k, lane_ty) in lanes.iter().enumerate() {
                    let (va, vb) = if ta == Type::Bool && k == 0 {
                        (self.as_bool01(a, wa[0]), self.as_bool01(b, wb[0]))
                    } else {
                        (wa[k], wb[k])
                    };
                    let cmp = match (lane_ty.is_float(), is_eq) {
                        (true, true) => self.v_bin(va, vb, F32X4_EQ),
                        (true, false) => self.v_bin(va, vb, F32X4_NE),
                        (false, true) => self.v_bin(va, vb, I32X4_EQ),
                        (false, false) => self.v_bin(va, vb, I32X4_NE),
                    };
                    acc = Some(match acc {
                        None => cmp,
                        Some(prev) => self.v_bin(prev, cmp, if is_eq { V128_AND } else { V128_OR }),
                    });
                }
                let m = acc.unwrap_or(if is_eq { self.all_ones } else { self.zero_v });
                if self.mask_bools[id.0 as usize] {
                    vec![m]
                } else {
                    vec![self.v_bin(m, self.ones_v, V128_AND)]
                }
            }
        }
    }

    fn v_shift_imm(&mut self, v: u32, count: i32, op: u32) -> u32 {
        let dst = self.local(Val::V128);
        self.local_get(v);
        self.i32_const(count);
        self.simd_op(op);
        self.local_set(dst);
        dst
    }

    fn emit_const_sdiv(&mut self, n: u32, d: i32, magic: SignedDivMagic, is_rem: bool) -> u32 {
        let q = match magic {
            SignedDivMagic::Pow2Pos { shift } => {
                let sign = self.v_shift_imm(n, 31, I32X4_SHR_S);
                let bias = self.v_shift_imm(sign, (32 - shift) as i32, I32X4_SHR_U);
                let adj = self.v_bin(n, bias, I32X4_ADD);
                self.v_shift_imm(adj, shift as i32, I32X4_SHR_S)
            }
            SignedDivMagic::Pow2Neg { shift } => {
                let sign = self.v_shift_imm(n, 31, I32X4_SHR_S);
                let bias = self.v_shift_imm(sign, (32 - shift) as i32, I32X4_SHR_U);
                let adj = self.v_bin(n, bias, I32X4_ADD);
                let qp = self.v_shift_imm(adj, shift as i32, I32X4_SHR_S);
                self.v_un(qp, I32X4_NEG)
            }
            SignedDivMagic::Magic {
                multiplier,
                shift,
                add_dividend,
                sub_dividend,
            } => {
                let mv = self.v128_splat_const(multiplier as u32);
                let lo64 = self.v_bin(n, mv, I64X2_EXTMUL_LOW_I32X4_S);
                let hi64 = self.v_bin(n, mv, I64X2_EXTMUL_HIGH_I32X4_S);
                let mut q = self.shuffle(
                    lo64,
                    hi64,
                    [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31],
                );
                if add_dividend {
                    q = self.v_bin(q, n, I32X4_ADD);
                } else if sub_dividend {
                    q = self.v_bin(q, n, I32X4_SUB);
                }
                if shift > 0 {
                    q = self.v_shift_imm(q, shift as i32, I32X4_SHR_S);
                }
                let qsign = self.v_shift_imm(q, 31, I32X4_SHR_U);
                self.v_bin(q, qsign, I32X4_ADD)
            }
        };
        if is_rem {
            let dv = self.v128_splat_const(d as u32);
            let qd = self.v_bin(q, dv, I32X4_MUL);
            self.v_bin(n, qd, I32X4_SUB)
        } else {
            q
        }
    }

    fn emit_fminmax(&mut self, a: u32, b: u32, is_max: bool) -> u32 {
        // Exact Rust `f32::min` / `f32::max` (NaN gives way to non-NaN, -0.0 < +0.0).
        let m = self.v_bin(a, b, if is_max { F32X4_MAX } else { F32X4_MIN });
        let a_ok = self.v_bin(a, a, F32X4_EQ);
        let b_ok = self.v_bin(b, b, F32X4_EQ);
        let r1 = self.v_bitselect(m, b, a_ok);
        self.v_bitselect(r1, a, b_ok)
    }

    fn emit_math1_f32(
        &mut self,
        v: u32,
        is_uniform: bool,
        scalar_name: &'static str,
        batch_name: &'static str,
    ) -> u32 {
        let dst = self.local(Val::V128);
        if is_uniform {
            self.local_get(v);
            self.simd_op_lane(F32X4_EXTRACT_LANE, 0);
            self.helper_call(scalar_name, &[Val::F32], Some(Val::F32));
            self.simd_op(F32X4_SPLAT);
            self.local_set(dst);
        } else {
            self.push_scratch_addr(self.math_a_off);
            self.local_get(v);
            self.v128_store(0);
            self.push_scratch_addr(self.math_a_off);
            self.helper_call(batch_name, &[Val::I32], None);
            self.push_scratch_addr(self.math_a_off);
            self.v128_load(0);
            self.local_set(dst);
        }
        dst
    }

    fn emit_math2_f32(
        &mut self,
        a: u32,
        b: u32,
        both_uniform: bool,
        scalar_name: &'static str,
        batch_name: &'static str,
    ) -> u32 {
        let dst = self.local(Val::V128);
        if both_uniform {
            self.local_get(a);
            self.simd_op_lane(F32X4_EXTRACT_LANE, 0);
            self.local_get(b);
            self.simd_op_lane(F32X4_EXTRACT_LANE, 0);
            self.helper_call(scalar_name, &[Val::F32, Val::F32], Some(Val::F32));
            self.simd_op(F32X4_SPLAT);
            self.local_set(dst);
        } else {
            self.push_scratch_addr(self.math_a_off);
            self.local_get(a);
            self.v128_store(0);
            self.push_scratch_addr(self.math_b_off);
            self.local_get(b);
            self.v128_store(0);
            self.push_scratch_addr(self.math_a_off);
            self.push_scratch_addr(self.math_b_off);
            self.helper_call(batch_name, &[Val::I32, Val::I32], None);
            self.push_scratch_addr(self.math_a_off);
            self.v128_load(0);
            self.local_set(dst);
        }
        dst
    }

    fn emit_intrinsic(
        &mut self,
        id: ValueId,
        ty: Type,
        intrinsic: Intrinsic,
        args: &[ValueId],
    ) -> Vec<u32> {
        let w: Vec<Vec<u32>> = args
            .iter()
            .map(|a| self.values[a.0 as usize].clone())
            .collect();
        let is_int0 = self.types[args[0].0 as usize].is_int_kind();

        let n_zip2 = || w[0].len().max(w[1].len());
        let get = |arg: usize, k: usize| {
            if w[arg].len() == 1 {
                w[arg][0]
            } else {
                w[arg][k]
            }
        };

        match intrinsic {
            Intrinsic::Floor => w[0].iter().map(|&v| self.v_un(v, F32X4_FLOOR)).collect(),
            Intrinsic::Ceil => w[0].iter().map(|&v| self.v_un(v, F32X4_CEIL)).collect(),
            Intrinsic::Trunc => w[0].iter().map(|&v| self.v_un(v, F32X4_TRUNC)).collect(),
            Intrinsic::Round => w[0].iter().map(|&v| self.v_un(v, F32X4_NEAREST)).collect(),
            Intrinsic::Sqrt => w[0].iter().map(|&v| self.v_un(v, F32X4_SQRT)).collect(),
            Intrinsic::Fract => w[0]
                .iter()
                .map(|&v| {
                    let fl = self.v_un(v, F32X4_FLOOR);
                    self.v_bin(v, fl, F32X4_SUB)
                })
                .collect(),
            Intrinsic::Abs => {
                let op = if is_int0 { I32X4_ABS } else { F32X4_ABS };
                w[0].iter().map(|&v| self.v_un(v, op)).collect()
            }
            Intrinsic::Sign if is_int0 => w[0]
                .iter()
                .map(|&v| {
                    let pos = self.v_bin(v, self.zero_v, I32X4_GT_S);
                    let neg = self.v_bin(v, self.zero_v, I32X4_LT_S);
                    let low = self.v_bitselect(self.all_ones, self.zero_v, neg);
                    self.v_bitselect(self.ones_v, low, pos)
                })
                .collect(),
            Intrinsic::Sign => {
                let one_f = self.v128_splat_const(1.0f32.to_bits());
                let neg_f = self.v128_splat_const((-1.0f32).to_bits());
                w[0].iter()
                    .map(|&v| {
                        let pos = self.v_bin(v, self.zero_v, F32X4_GT);
                        let neg = self.v_bin(v, self.zero_v, F32X4_LT);
                        let low = self.v_bitselect(neg_f, self.zero_v, neg);
                        self.v_bitselect(one_f, low, pos)
                    })
                    .collect()
            }
            Intrinsic::Min if is_int0 => (0..n_zip2())
                .map(|k| self.v_bin(get(0, k), get(1, k), I32X4_MIN_S))
                .collect(),
            Intrinsic::Max if is_int0 => (0..n_zip2())
                .map(|k| self.v_bin(get(0, k), get(1, k), I32X4_MAX_S))
                .collect(),
            Intrinsic::Min => (0..n_zip2())
                .map(|k| self.emit_fminmax(get(0, k), get(1, k), false))
                .collect(),
            Intrinsic::Max => (0..n_zip2())
                .map(|k| self.emit_fminmax(get(0, k), get(1, k), true))
                .collect(),
            Intrinsic::Clamp if is_int0 => {
                let n = w[0].len().max(w[1].len()).max(w[2].len());
                (0..n)
                    .map(|k| {
                        let lo = self.v_bin(get(0, k), get(1, k), I32X4_MAX_S);
                        self.v_bin(lo, get(2, k), I32X4_MIN_S)
                    })
                    .collect()
            }
            Intrinsic::Clamp => {
                let n = w[0].len().max(w[1].len()).max(w[2].len());
                (0..n)
                    .map(|k| {
                        let lo = self.emit_fminmax(get(0, k), get(1, k), true);
                        self.emit_fminmax(lo, get(2, k), false)
                    })
                    .collect()
            }
            Intrinsic::Mix => {
                let n = w[0].len().max(w[1].len()).max(w[2].len());
                (0..n)
                    .map(|k| {
                        let a = get(0, k);
                        let span = self.v_bin(get(1, k), a, F32X4_SUB);
                        let scaled = self.v_bin(span, get(2, k), F32X4_MUL);
                        self.v_bin(a, scaled, F32X4_ADD)
                    })
                    .collect()
            }
            Intrinsic::Step => {
                let one_f = self.v128_splat_const(1.0f32.to_bits());
                (0..n_zip2())
                    .map(|k| {
                        let ge = self.v_bin(get(1, k), get(0, k), F32X4_GE);
                        self.v_bitselect(one_f, self.zero_v, ge)
                    })
                    .collect()
            }
            Intrinsic::Smoothstep => {
                let n = w[0].len().max(w[1].len()).max(w[2].len());
                let one_f = self.v128_splat_const(1.0f32.to_bits());
                let two_f = self.v128_splat_const(2.0f32.to_bits());
                let three_f = self.v128_splat_const(3.0f32.to_bits());
                (0..n)
                    .map(|k| {
                        let e0 = get(0, k);
                        let e1 = get(1, k);
                        let x = get(2, k);
                        let num = self.v_bin(x, e0, F32X4_SUB);
                        let den = self.v_bin(e1, e0, F32X4_SUB);
                        let t = self.v_bin(num, den, F32X4_DIV);
                        let t = self.emit_fminmax(t, self.zero_v, true);
                        let t = self.emit_fminmax(t, one_f, false);
                        let t2 = self.v_bin(t, t, F32X4_MUL);
                        let two_t = self.v_bin(two_f, t, F32X4_MUL);
                        let three_m = self.v_bin(three_f, two_t, F32X4_SUB);
                        self.v_bin(t2, three_m, F32X4_MUL)
                    })
                    .collect()
            }
            Intrinsic::ToFloat => {
                let a0 = args[0];
                if self.types[a0.0 as usize] == Type::Bool {
                    let b01 = self.as_bool01(a0, w[0][0]);
                    vec![self.v_un(b01, F32X4_CONVERT_I32X4_S)]
                } else {
                    w[0].iter()
                        .map(|&v| self.v_un(v, F32X4_CONVERT_I32X4_S))
                        .collect()
                }
            }
            Intrinsic::ToInt => {
                let a0 = args[0];
                let a_ty = self.types[a0.0 as usize];
                if a_ty == Type::Bool {
                    vec![self.as_bool01(a0, w[0][0])]
                } else if a_ty.is_int_kind() {
                    w[0].clone()
                } else {
                    w[0].iter()
                        .map(|&v| self.v_un(v, I32X4_TRUNC_SAT_F32X4_S))
                        .collect()
                }
            }
            Intrinsic::AddWrap => vec![self.v_bin(w[0][0], w[1][0], I32X4_ADD)],
            Intrinsic::SubWrap => vec![self.v_bin(w[0][0], w[1][0], I32X4_SUB)],
            Intrinsic::MulWrap => vec![self.v_bin(w[0][0], w[1][0], I32X4_MUL)],
            Intrinsic::Popcount | Intrinsic::Clz | Intrinsic::Ctz => {
                let sop = match intrinsic {
                    Intrinsic::Popcount => I32_POPCNT,
                    Intrinsic::Clz => I32_CLZ,
                    _ => I32_CTZ,
                };
                let v = w[0][0];
                let dst = self.local(Val::V128);
                if self.uniform[args[0].0 as usize] {
                    self.local_get(v);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
                    self.byte(sop);
                    self.simd_op(I32X4_SPLAT);
                    self.local_set(dst);
                } else {
                    self.local_get(self.zero_v);
                    self.local_set(dst);
                    for lane in 0..4u8 {
                        self.local_get(dst);
                        self.local_get(v);
                        self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                        self.byte(sop);
                        self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                        self.local_set(dst);
                    }
                }
                vec![dst]
            }
            Intrinsic::Rotl | Intrinsic::Rotr => {
                let sop = if intrinsic == Intrinsic::Rotl {
                    I32_ROTL
                } else {
                    I32_ROTR
                };
                let (v, c) = (w[0][0], w[1][0]);
                let dst = self.local(Val::V128);
                self.local_get(self.zero_v);
                self.local_set(dst);
                for lane in 0..4u8 {
                    self.local_get(dst);
                    self.local_get(v);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                    self.local_get(c);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                    self.byte(sop);
                    self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                    self.local_set(dst);
                }
                vec![dst]
            }
            Intrinsic::Fma => {
                let n = w[0].len().max(w[1].len()).max(w[2].len());
                let all_unif = self.uniform[args[0].0 as usize]
                    && self.uniform[args[1].0 as usize]
                    && self.uniform[args[2].0 as usize];
                (0..n)
                    .map(|k| {
                        let (a, b, c) = (get(0, k), get(1, k), get(2, k));
                        let dst = self.local(Val::V128);
                        if all_unif {
                            self.local_get(a);
                            self.simd_op_lane(F32X4_EXTRACT_LANE, 0);
                            self.local_get(b);
                            self.simd_op_lane(F32X4_EXTRACT_LANE, 0);
                            self.local_get(c);
                            self.simd_op_lane(F32X4_EXTRACT_LANE, 0);
                            self.helper_call(
                                "entelechy_jit_fmaf",
                                &[Val::F32, Val::F32, Val::F32],
                                Some(Val::F32),
                            );
                            self.simd_op(F32X4_SPLAT);
                            self.local_set(dst);
                        } else {
                            self.local_get(self.zero_v);
                            self.local_set(dst);
                            for lane in 0..4u8 {
                                self.local_get(dst);
                                self.local_get(a);
                                self.simd_op_lane(F32X4_EXTRACT_LANE, lane);
                                self.local_get(b);
                                self.simd_op_lane(F32X4_EXTRACT_LANE, lane);
                                self.local_get(c);
                                self.simd_op_lane(F32X4_EXTRACT_LANE, lane);
                                self.helper_call(
                                    "entelechy_jit_fmaf",
                                    &[Val::F32, Val::F32, Val::F32],
                                    Some(Val::F32),
                                );
                                self.simd_op_lane(F32X4_REPLACE_LANE, lane);
                                self.local_set(dst);
                            }
                        }
                        dst
                    })
                    .collect()
            }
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
            | Intrinsic::Tanh => {
                let (s_name, b_name) = unary_math_names(intrinsic);
                let unif = self.uniform[args[0].0 as usize];
                w[0].iter()
                    .map(|&v| self.emit_math1_f32(v, unif, s_name, b_name))
                    .collect()
            }
            Intrinsic::Pow | Intrinsic::Atan2 => {
                let (s_name, b_name) = if intrinsic == Intrinsic::Pow {
                    ("entelechy_jit_powf", "entelechy_jit_pow4f")
                } else {
                    ("entelechy_jit_atan2f", "entelechy_jit_atan2_4f")
                };
                let unif = self.uniform[args[0].0 as usize] && self.uniform[args[1].0 as usize];
                (0..n_zip2())
                    .map(|k| self.emit_math2_f32(get(0, k), get(1, k), unif, s_name, b_name))
                    .collect()
            }
            Intrinsic::Ult => {
                let m = self.v_bin(w[0][0], w[1][0], I32X4_LT_U);
                if self.mask_bools[id.0 as usize] {
                    vec![m]
                } else {
                    vec![self.v_bin(m, self.ones_v, V128_AND)]
                }
            }
            Intrinsic::Udiv | Intrinsic::Urem => {
                let (x, y) = (w[0][0], w[1][0]);
                let trap_elided =
                    self.safety.safe_div_rem.contains(&id) || self.global_safe_div.contains(&id.0);
                let hw_safe = self.global_safe_div.contains(&id.0)
                    || (!self.predicated && self.safety.safe_div_rem.contains(&id));
                let safe_y = if hw_safe {
                    y
                } else {
                    let is_zero = self.v_bin(y, self.zero_v, I32X4_EQ);
                    if !trap_elided {
                        self.record_trap(is_zero);
                    }
                    self.v_bitselect(self.ones_v, y, is_zero)
                };
                let sop = if intrinsic == Intrinsic::Udiv {
                    I32_DIV_U
                } else {
                    I32_REM_U
                };
                let dst = self.local(Val::V128);
                self.local_get(self.zero_v);
                self.local_set(dst);
                for lane in 0..4u8 {
                    self.local_get(dst);
                    self.local_get(x);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                    self.local_get(safe_y);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                    self.byte(sop);
                    self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                    self.local_set(dst);
                }
                vec![dst]
            }
            Intrinsic::Mulhi | Intrinsic::Umulhi => {
                let (lo_op, hi_op) = if intrinsic == Intrinsic::Mulhi {
                    (I64X2_EXTMUL_LOW_I32X4_S, I64X2_EXTMUL_HIGH_I32X4_S)
                } else {
                    (I64X2_EXTMUL_LOW_I32X4_U, I64X2_EXTMUL_HIGH_I32X4_U)
                };
                let lo64 = self.v_bin(w[0][0], w[1][0], lo_op);
                let hi64 = self.v_bin(w[0][0], w[1][0], hi_op);
                vec![self.shuffle(
                    lo64,
                    hi64,
                    [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31],
                )]
            }
            Intrinsic::Bits | Intrinsic::FromBits => w[0].clone(),
            Intrinsic::StopGrad => {
                if ty == Type::Bool {
                    if self.mask_bools[id.0 as usize] {
                        vec![self.as_mask(args[0], w[0][0])]
                    } else {
                        vec![self.as_bool01(args[0], w[0][0])]
                    }
                } else {
                    w[0].clone()
                }
            }
            Intrinsic::ToDouble | Intrinsic::ToLong => {
                unreachable!("64-bit intrinsic filtered out")
            }
        }
    }

    // -------------------------------------------------------------------------
    // Memory Reads: Sample, At, Part, AtLinear, Subscript
    // -------------------------------------------------------------------------

    fn emit_sample(&mut self, id: ValueId, ty: Type, input: u32) -> Vec<u32> {
        let v = self.views[input as usize].expect("settled view");
        let enc = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .uniform_encoding()
            .unwrap_or(Encoding::Word);
        let n = layout::lanes(self.module, ty).len();
        let kinds = entelechy_ir::schema_of(ty, &self.module.structs)
            .map(|s| s.scalars().to_vec())
            .unwrap_or_default();

        // Fast contiguous path when `x_cur + 3 <= last_x` (i.e. all 4 lanes in-bounds on row).
        let can_fast = self.is_entry
            && ((enc == Encoding::Word && matches!(n, 1 | 2 | 4))
                || (n == 1
                    && matches!(
                        enc,
                        Encoding::U8 | Encoding::I8 | Encoding::U16 | Encoding::I16
                    )));

        if can_fast {
            let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
            self.local_get(self.x_cur);
            self.i32_const(3);
            self.byte(I32_ADD);
            self.local_get(v.last_x);
            self.byte(I32_LE_U);
            self.byte(IF);
            self.byte(0x40);
            {
                let base = self.local(Val::I32);
                self.local_get(v.words);
                self.local_get(v.row);
                self.local_get(self.x_cur);
                self.byte(I32_ADD);
                self.local_get(v.element);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                self.local_set(base);

                let loaded = self.emit_load_contiguous_quad(base, enc, n, &kinds);
                for (&dst, src) in out.iter().zip(loaded) {
                    self.local_get(src);
                    self.local_set(dst);
                }
            }
            self.byte(ELSE);
            {
                let last_x_v = self.local(Val::V128);
                self.local_get(v.last_x);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_x_v);
                let cx = self.v_bin(self.x_vec, last_x_v, I32X4_MIN_U);
                let row_v = self.local(Val::V128);
                self.local_get(v.row);
                self.simd_op(I32X4_SPLAT);
                self.local_set(row_v);
                let idx_v = self.v_bin(row_v, cx, I32X4_ADD);
                let gathered = self.emit_gather_elements(v, enc, idx_v, 0, n, &kinds);
                for (&dst, src) in out.iter().zip(gathered) {
                    self.local_get(src);
                    self.local_set(dst);
                }
            }
            self.byte(END);
            if ty == Type::Bool && self.mask_bools[id.0 as usize] {
                return vec![self.v_bin(out[0], self.zero_v, I32X4_NE)];
            }
            return out;
        }

        let last_x_v = self.local(Val::V128);
        self.local_get(v.last_x);
        self.simd_op(I32X4_SPLAT);
        self.local_set(last_x_v);
        let cx = self.v_bin(self.x_vec, last_x_v, I32X4_MIN_U);
        let row_v = self.local(Val::V128);
        self.local_get(v.row);
        self.simd_op(I32X4_SPLAT);
        self.local_set(row_v);
        let idx_v = self.v_bin(row_v, cx, I32X4_ADD);
        let out = self.emit_gather_elements(v, enc, idx_v, 0, n, &kinds);
        if ty == Type::Bool && self.mask_bools[id.0 as usize] {
            vec![self.v_bin(out[0], self.zero_v, I32X4_NE)]
        } else {
            out
        }
    }

    fn emit_load_contiguous_quad(
        &mut self,
        base: u32,
        enc: Encoding,
        n: usize,
        kinds: &[Scalar],
    ) -> Vec<u32> {
        if enc != Encoding::Word {
            let raw = self.local(Val::V128);
            self.local_get(base);
            match enc {
                Encoding::U8 => {
                    self.v128_load_align0(V128_LOAD32_ZERO, 0);
                    self.simd_op(I16X8_EXTEND_LOW_I8X16_U);
                    self.simd_op(I32X4_EXTEND_LOW_I16X8_U);
                }
                Encoding::I8 => {
                    self.v128_load_align0(V128_LOAD32_ZERO, 0);
                    self.simd_op(I16X8_EXTEND_LOW_I8X16_S);
                    self.simd_op(I32X4_EXTEND_LOW_I16X8_S);
                }
                Encoding::U16 => {
                    self.v128_load_align0(V128_LOAD64_ZERO, 0);
                    self.simd_op(I32X4_EXTEND_LOW_I16X8_U);
                }
                Encoding::I16 => {
                    self.v128_load_align0(V128_LOAD64_ZERO, 0);
                    self.simd_op(I32X4_EXTEND_LOW_I16X8_S);
                }
                _ => unreachable!(),
            }
            self.local_set(raw);
            if kinds.first() == Some(&Scalar::Bool) {
                let nz = self.v_bin(raw, self.zero_v, I32X4_NE);
                return vec![self.v_bin(nz, self.ones_v, V128_AND)];
            }
            return vec![raw];
        }
        match n {
            1 => {
                let v = self.local(Val::V128);
                self.local_get(base);
                self.v128_load(0);
                self.local_set(v);
                vec![v]
            }
            2 => {
                let q0 = self.local(Val::V128);
                let q1 = self.local(Val::V128);
                self.local_get(base);
                self.v128_load(0);
                self.local_set(q0);
                self.local_get(base);
                self.v128_load(16);
                self.local_set(q1);
                let x = self.shuffle(
                    q0,
                    q1,
                    [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27],
                );
                let y = self.shuffle(
                    q0,
                    q1,
                    [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31],
                );
                vec![x, y]
            }
            4 => {
                let mut qs = [0u32; 4];
                for (i, q) in qs.iter_mut().enumerate() {
                    *q = self.local(Val::V128);
                    self.local_get(base);
                    self.v128_load((i * 16) as u32);
                    self.local_set(*q);
                }
                // 4x4 transpose AoS -> SoA!
                let t0 = self.shuffle(
                    qs[0],
                    qs[1],
                    [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
                );
                let t1 = self.shuffle(
                    qs[0],
                    qs[1],
                    [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
                );
                let t2 = self.shuffle(
                    qs[2],
                    qs[3],
                    [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
                );
                let t3 = self.shuffle(
                    qs[2],
                    qs[3],
                    [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
                );
                let r = self.shuffle(
                    t0,
                    t2,
                    [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
                );
                let g = self.shuffle(
                    t0,
                    t2,
                    [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31],
                );
                let b = self.shuffle(
                    t1,
                    t3,
                    [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
                );
                let a = self.shuffle(
                    t1,
                    t3,
                    [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31],
                );
                vec![r, g, b, a]
            }
            _ => unreachable!(),
        }
    }

    fn emit_at(&mut self, id: ValueId, ty: Type, input: u32, address: ValueId) -> Vec<u32> {
        let v = self.views[input as usize].expect("settled view");
        let enc = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .uniform_encoding()
            .unwrap_or(Encoding::Word);
        let n = layout::lanes(self.module, ty).len();
        let kinds = entelechy_ir::schema_of(ty, &self.module.structs)
            .map(|s| s.scalars().to_vec())
            .unwrap_or_default();

        // Fast 2D stencil path: `at(grid, coord() + vec2(dx, dy))` -> contiguous `v128.load`!
        if self.is_entry
            && let Some(&(dx, dy)) = self.stencil_2d.get(&address.0)
            && enc == Encoding::Word
            && matches!(n, 1 | 2 | 4)
        {
            let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
            let xs = self.local(Val::I32);
            self.local_get(self.x_cur);
            if dx != 0 {
                self.i32_const(dx);
                self.byte(I32_ADD);
            }
            self.local_set(xs);
            // Contiguous iff `xs >= 0` AND `xs + 3 <= last_x` (signed check handles negative xs).
            self.local_get(xs);
            self.i32_const(0);
            self.byte(I32_GE_S);
            self.local_get(xs);
            self.i32_const(3);
            self.byte(I32_ADD);
            self.local_get(v.last_x);
            self.byte(I32_LE_U);
            self.byte(I32_AND);
            self.byte(IF);
            self.byte(0x40);
            {
                // Clamp y + dy into [0, last_y].
                let y_s = self.local(Val::I32);
                self.local_get(self.y_vec);
                self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
                if dy != 0 {
                    self.i32_const(dy);
                    self.byte(I32_ADD);
                }
                self.local_set(y_s);
                let cy = self.local(Val::I32);
                self.local_get(y_s);
                self.i32_const(0);
                self.local_get(y_s);
                self.i32_const(0);
                self.byte(I32_GT_S);
                self.byte(SELECT);
                self.local_set(cy);
                let cy = self.emit_umin_i32(cy, v.last_y);

                let base = self.local(Val::I32);
                self.local_get(v.words);
                self.local_get(cy);
                self.local_get(v.width);
                self.byte(I32_MUL);
                self.local_get(xs);
                self.byte(I32_ADD);
                self.local_get(v.element);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                self.local_set(base);

                let loaded = self.emit_load_contiguous_quad(base, enc, n, &kinds);
                for (&dst, src) in out.iter().zip(loaded) {
                    self.local_get(src);
                    self.local_set(dst);
                }
            }
            self.byte(ELSE);
            {
                let idx_v = self.compute_address_indices(id, v, address);
                let gathered = self.emit_gather_elements(v, enc, idx_v, 0, n, &kinds);
                for (&dst, src) in out.iter().zip(gathered) {
                    self.local_get(src);
                    self.local_set(dst);
                }
            }
            self.byte(END);
            if ty == Type::Bool && self.mask_bools[id.0 as usize] {
                return vec![self.v_bin(out[0], self.zero_v, I32X4_NE)];
            }
            return out;
        }

        let idx_v = self.compute_address_indices(id, v, address);
        let out = if self.uniform[address.0 as usize] {
            self.emit_load_uniform_element(v, enc, idx_v, 0, n, &kinds)
        } else {
            self.emit_gather_elements(v, enc, idx_v, 0, n, &kinds)
        };
        if ty == Type::Bool && self.mask_bools[id.0 as usize] {
            vec![self.v_bin(out[0], self.zero_v, I32X4_NE)]
        } else {
            out
        }
    }

    fn emit_part(
        &mut self,
        id: ValueId,
        ty: Type,
        input: u32,
        at: Option<ValueId>,
        path: &[Step],
    ) -> Vec<u32> {
        let v = self.views[input as usize].expect("settled view");
        let port_ty = self.module.manifest.inputs[input as usize].element();
        let port_words = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .value_words();
        let enc = self.module.manifest.inputs[input as usize]
            .ty
            .schema
            .uniform_encoding()
            .unwrap_or(Encoding::Word);
        let unit = enc.bytes() as u32;
        let n = layout::lanes(self.module, ty).len();
        let kinds = entelechy_ir::schema_of(ty, &self.module.structs)
            .map(|s| s.scalars().to_vec())
            .unwrap_or_default();

        let pl = entelechy_ir::part_layout(&self.module.structs, port_ty, path)
            .expect("validated part path");

        let idx_v = match at {
            Some(addr) => self.compute_address_indices(id, v, addr),
            None => {
                let last_x_v = self.local(Val::V128);
                self.local_get(v.last_x);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_x_v);
                let cx = self.v_bin(self.x_vec, last_x_v, I32X4_MIN_U);
                let row_v = self.local(Val::V128);
                self.local_get(v.row);
                self.simd_op(I32X4_SPLAT);
                self.local_set(row_v);
                self.v_bin(row_v, cx, I32X4_ADD)
            }
        };

        let out = if pl.steps.is_empty() {
            let static_words = pl.base.min(port_words.saturating_sub(n));
            let byte_off = (static_words as u32) * unit;
            if at.is_some_and(|a| self.uniform[a.0 as usize]) {
                self.emit_load_uniform_element(v, enc, idx_v, byte_off, n, &kinds)
            } else {
                self.emit_gather_elements(v, enc, idx_v, byte_off, n, &kinds)
            }
        } else {
            let mut off_v = self.v128_splat_const(pl.base as u32);
            for (step_idx, count, stride) in pl.steps {
                let iv = self.values[step_idx.0 as usize][0];
                let last_v = self.v128_splat_const((count as u32).saturating_sub(1));
                let lo = self.v_bin(iv, self.zero_v, I32X4_MAX_S);
                let cl = self.v_bin(lo, last_v, I32X4_MIN_S);
                let sv = self.v128_splat_const(stride as u32);
                let scaled = self.v_bin(cl, sv, I32X4_MUL);
                off_v = self.v_bin(off_v, scaled, I32X4_ADD);
            }
            let max_w = self.v128_splat_const(port_words.saturating_sub(n) as u32);
            let held = self.v_bin(off_v, max_w, I32X4_MIN_S);
            let inside = self.v_bin(held, self.zero_v, I32X4_MAX_S);
            let unit_v = self.v128_splat_const(unit);
            let byte_off_v = self.v_bin(inside, unit_v, I32X4_MUL);
            self.emit_gather_elements_dyn_off(v, enc, idx_v, byte_off_v, n, &kinds)
        };

        if ty == Type::Bool && self.mask_bools[id.0 as usize] {
            vec![self.v_bin(out[0], self.zero_v, I32X4_NE)]
        } else {
            out
        }
    }

    fn emit_gather_elements_dyn_off(
        &mut self,
        v: SettledView,
        enc: Encoding,
        idx_v: u32,
        byte_off_v: u32,
        n: usize,
        kinds: &[Scalar],
    ) -> Vec<u32> {
        let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        for &d in &out {
            self.local_get(self.zero_v);
            self.local_set(d);
        }
        let unit = enc.bytes() as u32;
        let ptr = self.local(Val::I32);
        for lane in 0..4u8 {
            self.local_get(v.words);
            self.local_get(idx_v);
            self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
            self.local_get(v.element);
            self.byte(I32_MUL);
            self.byte(I32_ADD);
            self.local_get(byte_off_v);
            self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
            self.byte(I32_ADD);
            self.local_set(ptr);
            for (k, &d) in out.iter().enumerate() {
                let is_bool = kinds.get(k) == Some(&Scalar::Bool);
                self.local_get(d);
                self.emit_load_scalar_word(ptr, enc, (k as u32) * unit, is_bool);
                self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                self.local_set(d);
            }
        }
        out
    }

    fn compute_address_indices(&mut self, id: ValueId, v: SettledView, address: ValueId) -> u32 {
        let addr_ty = self.types[address.0 as usize];
        let av = self.values[address.0 as usize].clone();
        match addr_ty {
            Type::Int => {
                if !self.predicated && self.safety.in_bounds_rows_at.contains(&id) {
                    av[0]
                } else {
                    let last_v = self.local(Val::V128);
                    self.local_get(v.last_elem);
                    self.simd_op(I32X4_SPLAT);
                    self.local_set(last_v);
                    let lo = self.v_bin(av[0], self.zero_v, I32X4_MAX_S);
                    self.v_bin(lo, last_v, I32X4_MIN_S)
                }
            }
            Type::Float => self.clamp_floor_u32(av[0], v.last_elem),
            Type::IVec2 => {
                let last_x_v = self.local(Val::V128);
                self.local_get(v.last_x);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_x_v);
                let last_y_v = self.local(Val::V128);
                self.local_get(v.last_y);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_y_v);
                let lo_x = self.v_bin(av[0], self.zero_v, I32X4_MAX_S);
                let cx = self.v_bin(lo_x, last_x_v, I32X4_MIN_S);
                let lo_y = self.v_bin(av[1], self.zero_v, I32X4_MAX_S);
                let cy = self.v_bin(lo_y, last_y_v, I32X4_MIN_S);
                let w_v = self.local(Val::V128);
                self.local_get(v.width);
                self.simd_op(I32X4_SPLAT);
                self.local_set(w_v);
                let row = self.v_bin(cy, w_v, I32X4_MUL);
                self.v_bin(row, cx, I32X4_ADD)
            }
            Type::IVec3 => {
                let last_x_v = self.local(Val::V128);
                self.local_get(v.last_x);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_x_v);
                let last_y_v = self.local(Val::V128);
                self.local_get(v.last_y);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_y_v);
                let last_z_v = self.local(Val::V128);
                self.local_get(v.last_z);
                self.simd_op(I32X4_SPLAT);
                self.local_set(last_z_v);
                let lo_x = self.v_bin(av[0], self.zero_v, I32X4_MAX_S);
                let cx = self.v_bin(lo_x, last_x_v, I32X4_MIN_S);
                let lo_y = self.v_bin(av[1], self.zero_v, I32X4_MAX_S);
                let cy = self.v_bin(lo_y, last_y_v, I32X4_MIN_S);
                let lo_z = self.v_bin(av[2], self.zero_v, I32X4_MAX_S);
                let cz = self.v_bin(lo_z, last_z_v, I32X4_MIN_S);
                let h_v = self.local(Val::V128);
                self.local_get(v.height);
                self.simd_op(I32X4_SPLAT);
                self.local_set(h_v);
                let w_v = self.local(Val::V128);
                self.local_get(v.width);
                self.simd_op(I32X4_SPLAT);
                self.local_set(w_v);
                let layer = self.v_bin(cz, h_v, I32X4_MUL);
                let yz = self.v_bin(layer, cy, I32X4_ADD);
                let row = self.v_bin(yz, w_v, I32X4_MUL);
                self.v_bin(row, cx, I32X4_ADD)
            }
            Type::Vec2 => {
                let cx = self.clamp_floor_u32(av[0], v.last_x);
                let cy = self.clamp_floor_u32(av[1], v.last_y);
                let w_v = self.local(Val::V128);
                self.local_get(v.width);
                self.simd_op(I32X4_SPLAT);
                self.local_set(w_v);
                let row = self.v_bin(cy, w_v, I32X4_MUL);
                self.v_bin(row, cx, I32X4_ADD)
            }
            Type::Vec3 => {
                let cx = self.clamp_floor_u32(av[0], v.last_x);
                let cy = self.clamp_floor_u32(av[1], v.last_y);
                let cz = self.clamp_floor_u32(av[2], v.last_z);
                let h_v = self.local(Val::V128);
                self.local_get(v.height);
                self.simd_op(I32X4_SPLAT);
                self.local_set(h_v);
                let w_v = self.local(Val::V128);
                self.local_get(v.width);
                self.simd_op(I32X4_SPLAT);
                self.local_set(w_v);
                let layer = self.v_bin(cz, h_v, I32X4_MUL);
                let yz = self.v_bin(layer, cy, I32X4_ADD);
                let row = self.v_bin(yz, w_v, I32X4_MUL);
                self.v_bin(row, cx, I32X4_ADD)
            }
            _ => unreachable!("invalid address type"),
        }
    }

    fn clamp_floor_u32(&mut self, coord_f: u32, last_scalar: u32) -> u32 {
        let fl = self.v_un(coord_f, F32X4_FLOOR);
        let i = self.v_un(fl, I32X4_TRUNC_SAT_F32X4_S);
        let lo = self.v_bin(i, self.zero_v, I32X4_MAX_S);
        let last_v = self.local(Val::V128);
        self.local_get(last_scalar);
        self.simd_op(I32X4_SPLAT);
        self.local_set(last_v);
        self.v_bin(lo, last_v, I32X4_MIN_S)
    }

    fn emit_load_scalar_word(&mut self, addr: u32, enc: Encoding, off: u32, is_bool: bool) {
        self.local_get(addr);
        match enc {
            Encoding::Word => self.i32_load(off),
            Encoding::U8 => {
                self.byte(I32_LOAD8_U);
                self.uleb(0);
                self.uleb(off);
            }
            Encoding::I8 => {
                self.byte(I32_LOAD8_S);
                self.uleb(0);
                self.uleb(off);
            }
            Encoding::U16 => {
                self.byte(I32_LOAD16_U);
                self.uleb(1);
                self.uleb(off);
            }
            Encoding::I16 => {
                self.byte(I32_LOAD16_S);
                self.uleb(1);
                self.uleb(off);
            }
            Encoding::F16 => {
                self.byte(I32_LOAD16_U);
                self.uleb(1);
                self.uleb(off);
                self.helper_call("entelechy_jit_half", &[Val::I32], Some(Val::I32));
            }
            Encoding::Unorm8 => {
                self.byte(I32_LOAD8_U);
                self.uleb(0);
                self.uleb(off);
                self.byte(F32_CONVERT_I32_U);
                self.byte(F32_CONST);
                self.code
                    .extend_from_slice(&encoding::UNORM8.to_bits().to_le_bytes());
                self.byte(F32_MUL);
                self.byte(I32_REINTERPRET_F32);
            }
            Encoding::Unorm16 => {
                self.byte(I32_LOAD16_U);
                self.uleb(1);
                self.uleb(off);
                self.byte(F32_CONVERT_I32_U);
                self.byte(F32_CONST);
                self.code
                    .extend_from_slice(&encoding::UNORM16.to_bits().to_le_bytes());
                self.byte(F32_MUL);
                self.byte(I32_REINTERPRET_F32);
            }
            Encoding::Snorm8 => {
                self.byte(I32_LOAD8_S);
                self.uleb(0);
                self.uleb(off);
                self.byte(F32_CONVERT_I32_S);
                self.byte(F32_CONST);
                self.code
                    .extend_from_slice(&encoding::SNORM8.to_bits().to_le_bytes());
                self.byte(F32_MUL);
                self.byte(F32_CONST);
                self.code
                    .extend_from_slice(&(-1.0f32).to_bits().to_le_bytes());
                self.byte(F32_MAX);
                self.byte(I32_REINTERPRET_F32);
            }
        }
        if is_bool && enc != Encoding::Word {
            self.i32_const(0);
            self.byte(I32_NE);
        }
    }

    fn emit_load_uniform_element(
        &mut self,
        v: SettledView,
        enc: Encoding,
        idx_v: u32,
        byte_off: u32,
        n: usize,
        kinds: &[Scalar],
    ) -> Vec<u32> {
        let base = self.local(Val::I32);
        self.local_get(v.words);
        self.local_get(idx_v);
        self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
        self.local_get(v.element);
        self.byte(I32_MUL);
        self.byte(I32_ADD);
        if byte_off != 0 {
            self.i32_const(byte_off as i32);
            self.byte(I32_ADD);
        }
        self.local_set(base);

        let unit = enc.bytes() as u32;
        (0..n)
            .map(|k| {
                let dst = self.local(Val::V128);
                let is_bool = kinds.get(k) == Some(&Scalar::Bool);
                if enc == Encoding::Word {
                    self.local_get(base);
                    self.v128_load_align0(V128_LOAD32_SPLAT, (k as u32) * 4);
                } else {
                    self.emit_load_scalar_word(base, enc, (k as u32) * unit, is_bool);
                    self.simd_op(I32X4_SPLAT);
                }
                self.local_set(dst);
                dst
            })
            .collect()
    }

    fn emit_gather_elements(
        &mut self,
        v: SettledView,
        enc: Encoding,
        idx_v: u32,
        byte_off: u32,
        n: usize,
        kinds: &[Scalar],
    ) -> Vec<u32> {
        let has_bool = kinds.contains(&Scalar::Bool);

        // Fast path: 4-word wide elements (Vec4 / IVec4 / RGBA32F) via 4x `v128.load` + 4x4 transpose.
        if enc == Encoding::Word && n == 4 {
            let mut pix = [0u32; 4];
            let ptr = self.local(Val::I32);
            for (lane, slot) in pix.iter_mut().enumerate() {
                self.local_get(v.words);
                self.local_get(idx_v);
                self.simd_op_lane(I32X4_EXTRACT_LANE, lane as u8);
                self.local_get(v.element);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                if byte_off != 0 {
                    self.i32_const(byte_off as i32);
                    self.byte(I32_ADD);
                }
                self.local_set(ptr);
                let p = self.local(Val::V128);
                self.local_get(ptr);
                self.v128_load(0);
                self.local_set(p);
                *slot = p;
            }
            let t0 = self.shuffle(
                pix[0],
                pix[1],
                [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
            );
            let t1 = self.shuffle(
                pix[0],
                pix[1],
                [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
            );
            let t2 = self.shuffle(
                pix[2],
                pix[3],
                [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
            );
            let t3 = self.shuffle(
                pix[2],
                pix[3],
                [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
            );
            let c0 = self.shuffle(
                t0,
                t2,
                [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
            );
            let c1 = self.shuffle(
                t0,
                t2,
                [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31],
            );
            let c2 = self.shuffle(
                t1,
                t3,
                [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
            );
            let c3 = self.shuffle(
                t1,
                t3,
                [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31],
            );
            return vec![c0, c1, c2, c3];
        }

        // Fast path: 2-word wide elements (Vec2 / IVec2) via 4x `v128.load64_zero` + 2x2 transpose.
        if enc == Encoding::Word && n == 2 {
            let mut pix = [0u32; 4];
            let ptr = self.local(Val::I32);
            for (lane, slot) in pix.iter_mut().enumerate() {
                self.local_get(v.words);
                self.local_get(idx_v);
                self.simd_op_lane(I32X4_EXTRACT_LANE, lane as u8);
                self.local_get(v.element);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                if byte_off != 0 {
                    self.i32_const(byte_off as i32);
                    self.byte(I32_ADD);
                }
                self.local_set(ptr);
                let p = self.local(Val::V128);
                self.local_get(ptr);
                self.v128_load_align0(V128_LOAD64_ZERO, 0);
                self.local_set(p);
                *slot = p;
            }
            let q0 = self.shuffle(
                pix[0],
                pix[1],
                [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
            );
            let q1 = self.shuffle(
                pix[2],
                pix[3],
                [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
            );
            let c0 = self.shuffle(
                q0,
                q1,
                [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
            );
            let c1 = self.shuffle(
                q0,
                q1,
                [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31],
            );
            return vec![c0, c1];
        }

        // Fast path: RGBA8 (`Unorm8`, 4 channels) via 4x packed `i32.load` + SIMD byte deinterleave.
        if enc == Encoding::Unorm8 && n == 4 && !has_bool {
            let packed = self.local(Val::V128);
            let ptr = self.local(Val::I32);
            for lane in 0..4u8 {
                self.local_get(v.words);
                self.local_get(idx_v);
                self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                self.local_get(v.element);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                if byte_off != 0 {
                    self.i32_const(byte_off as i32);
                    self.byte(I32_ADD);
                }
                self.local_set(ptr);
                if lane == 0 {
                    self.local_get(ptr);
                    self.v128_load_align0(V128_LOAD32_ZERO, 0);
                } else {
                    self.local_get(packed);
                    self.local_get(ptr);
                    self.byte(I32_LOAD);
                    self.uleb(0);
                    self.uleb(0);
                    self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                }
                self.local_set(packed);
            }
            let scale = self.v128_splat_const(encoding::UNORM8.to_bits());
            let mut out = Vec::with_capacity(4);
            for k in 0..4u8 {
                let bytes = self.shuffle(
                    packed,
                    self.zero_v,
                    [
                        k,
                        16,
                        16,
                        16,
                        4 + k,
                        16,
                        16,
                        16,
                        8 + k,
                        16,
                        16,
                        16,
                        12 + k,
                        16,
                        16,
                        16,
                    ],
                );
                let flt = self.v_un(bytes, F32X4_CONVERT_I32X4_U);
                out.push(self.v_bin(flt, scale, F32X4_MUL));
            }
            return out;
        }

        // Fast path: single-channel R8 (`Unorm8`, 1 channel) via 4x `i32.load8_u` + 1 SIMD convert/mul.
        if enc == Encoding::Unorm8 && n == 1 && !has_bool {
            let acc = self.local(Val::V128);
            self.local_get(self.zero_v);
            self.local_set(acc);
            for lane in 0..4u8 {
                self.local_get(acc);
                self.local_get(v.words);
                self.local_get(idx_v);
                self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                self.local_get(v.element);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                if byte_off != 0 {
                    self.i32_const(byte_off as i32);
                    self.byte(I32_ADD);
                }
                self.byte(I32_LOAD8_U);
                self.uleb(0);
                self.uleb(0);
                self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                self.local_set(acc);
            }
            let scale = self.v128_splat_const(encoding::UNORM8.to_bits());
            let flt = self.v_un(acc, F32X4_CONVERT_I32X4_U);
            return vec![self.v_bin(flt, scale, F32X4_MUL)];
        }

        let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        for &d in &out {
            self.local_get(self.zero_v);
            self.local_set(d);
        }
        let unit = enc.bytes() as u32;
        let ptr = self.local(Val::I32);
        for lane in 0..4u8 {
            self.local_get(v.words);
            self.local_get(idx_v);
            self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
            self.local_get(v.element);
            self.byte(I32_MUL);
            self.byte(I32_ADD);
            if byte_off != 0 {
                self.i32_const(byte_off as i32);
                self.byte(I32_ADD);
            }
            self.local_set(ptr);
            for (k, &d) in out.iter().enumerate() {
                let is_bool = kinds.get(k) == Some(&Scalar::Bool);
                self.local_get(d);
                self.emit_load_scalar_word(ptr, enc, (k as u32) * unit, is_bool);
                self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                self.local_set(d);
            }
        }
        out
    }

    /// Computes `(lower_u32x4, upper_u32x4, weight_f32x4)` matching
    /// [`entelechy_rules::linear_axis`] bit-for-bit across all 4 SIMD lanes.
    fn emit_linear_axis(&mut self, val: u32, last_scalar: u32) -> (u32, u32, u32) {
        let half = self.v128_splat_const(0.5f32.to_bits());
        let one_f = self.v128_splat_const(1.0f32.to_bits());
        let last_v = self.local(Val::V128);
        self.local_get(last_scalar);
        self.simd_op(I32X4_SPLAT);
        self.local_set(last_v);

        let is_ord = self.v_bin(val, val, F32X4_EQ);
        let shifted = self.v_bin(val, half, F32X4_SUB);
        let t = self.v_bitselect(shifted, self.zero_v, is_ord);
        let fl = self.v_un(t, F32X4_FLOOR);
        let trunc_u = self.v_un(fl, I32X4_TRUNC_SAT_F32X4_U);
        let lower = self.v_bin(trunc_u, last_v, I32X4_MIN_U);
        let plus1 = self.v_bin(lower, self.ones_v, I32X4_ADD);
        let upper = self.v_bin(plus1, last_v, I32X4_MIN_U);
        let diff = self.v_bin(t, fl, F32X4_SUB);
        let ge_zero = self.v_bin(diff, self.zero_v, F32X4_MAX);
        let clamped = self.v_bin(ge_zero, one_f, F32X4_MIN);
        let lt_zero = self.v_bin(t, self.zero_v, F32X4_LT);
        let weight = self.v_bitselect(self.zero_v, clamped, lt_zero);
        (lower, upper, weight)
    }

    fn emit_linear_corner(
        &mut self,
        v: SettledView,
        enc: Encoding,
        idx_v: u32,
        weight_v: u32,
        sums: &[u32],
        is_uniform: bool,
    ) {
        let nz = self.v_bin(weight_v, self.zero_v, F32X4_NE);
        self.local_get(nz);
        self.simd_op(V128_ANY_TRUE);
        self.byte(IF);
        self.byte(0x40);
        let tex = if is_uniform {
            self.emit_load_uniform_element(v, enc, idx_v, 0, sums.len(), &[])
        } else {
            self.emit_gather_elements(v, enc, idx_v, 0, sums.len(), &[])
        };
        for (&sum, t) in sums.iter().zip(tex) {
            let prod = self.v_bin(t, weight_v, F32X4_MUL);
            let added = self.v_bin(sum, prod, F32X4_ADD);
            let next = self.v_bitselect(added, sum, nz);
            self.local_get(next);
            self.local_set(sum);
        }
        self.byte(END);
    }

    fn emit_at_linear(&mut self, ty: Type, input: u32, position: ValueId) -> Vec<u32> {
        let pos_ty = self.types[position.0 as usize];
        let pv = self.values[position.0 as usize].clone();
        let n = layout::lanes(self.module, ty).len();
        let enc = port_encoding(self.module, input);
        let is_uniform = self.uniform[position.0 as usize];

        if can_inline_linear(enc, pos_ty, ty, n)
            && let Some(v) = self.views[input as usize]
        {
            let one_f = self.v128_splat_const(1.0f32.to_bits());
            let (x0, x1, fx) = self.emit_linear_axis(pv[0], v.last_x);
            let omx = self.v_bin(one_f, fx, F32X4_SUB);
            let sums: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
            for &s in &sums {
                self.local_get(self.zero_v);
                self.local_set(s);
            }
            match pos_ty {
                Type::Float => {
                    self.emit_linear_corner(v, enc, x0, omx, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, x1, fx, &sums, is_uniform);
                }
                Type::Vec2 => {
                    let (y0, y1, fy) = self.emit_linear_axis(pv[1], v.last_y);
                    let omy = self.v_bin(one_f, fy, F32X4_SUB);
                    let w_v = self.local(Val::V128);
                    self.local_get(v.width);
                    self.simd_op(I32X4_SPLAT);
                    self.local_set(w_v);
                    let row0 = self.v_bin(y0, w_v, I32X4_MUL);
                    let row1 = self.v_bin(y1, w_v, I32X4_MUL);
                    let idx00 = self.v_bin(row0, x0, I32X4_ADD);
                    let idx10 = self.v_bin(row0, x1, I32X4_ADD);
                    let idx01 = self.v_bin(row1, x0, I32X4_ADD);
                    let idx11 = self.v_bin(row1, x1, I32X4_ADD);
                    let w00 = self.v_bin(omx, omy, F32X4_MUL);
                    let w10 = self.v_bin(fx, omy, F32X4_MUL);
                    let w01 = self.v_bin(omx, fy, F32X4_MUL);
                    let w11 = self.v_bin(fx, fy, F32X4_MUL);
                    self.emit_linear_corner(v, enc, idx00, w00, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, idx10, w10, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, idx01, w01, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, idx11, w11, &sums, is_uniform);
                }
                Type::Vec3 => {
                    let (y0, y1, fy) = self.emit_linear_axis(pv[1], v.last_y);
                    let omy = self.v_bin(one_f, fy, F32X4_SUB);
                    let (z0, z1, fz) = self.emit_linear_axis(pv[2], v.last_z);
                    let omz = self.v_bin(one_f, fz, F32X4_SUB);
                    let w_v = self.local(Val::V128);
                    self.local_get(v.width);
                    self.simd_op(I32X4_SPLAT);
                    self.local_set(w_v);
                    let h_v = self.local(Val::V128);
                    self.local_get(v.height);
                    self.simd_op(I32X4_SPLAT);
                    self.local_set(h_v);
                    let z0h = self.v_bin(z0, h_v, I32X4_MUL);
                    let z1h = self.v_bin(z1, h_v, I32X4_MUL);
                    let z0y0 = self.v_bin(z0h, y0, I32X4_ADD);
                    let z0y1 = self.v_bin(z0h, y1, I32X4_ADD);
                    let z1y0 = self.v_bin(z1h, y0, I32X4_ADD);
                    let z1y1 = self.v_bin(z1h, y1, I32X4_ADD);
                    let r00 = self.v_bin(z0y0, w_v, I32X4_MUL);
                    let r10 = self.v_bin(z0y1, w_v, I32X4_MUL);
                    let r01 = self.v_bin(z1y0, w_v, I32X4_MUL);
                    let r11 = self.v_bin(z1y1, w_v, I32X4_MUL);
                    let w00 = self.v_bin(omx, omy, F32X4_MUL);
                    let w10 = self.v_bin(fx, omy, F32X4_MUL);
                    let w01 = self.v_bin(omx, fy, F32X4_MUL);
                    let w11 = self.v_bin(fx, fy, F32X4_MUL);
                    let i000 = self.v_bin(r00, x0, I32X4_ADD);
                    let i100 = self.v_bin(r00, x1, I32X4_ADD);
                    let i010 = self.v_bin(r10, x0, I32X4_ADD);
                    let i110 = self.v_bin(r10, x1, I32X4_ADD);
                    let i001 = self.v_bin(r01, x0, I32X4_ADD);
                    let i101 = self.v_bin(r01, x1, I32X4_ADD);
                    let i011 = self.v_bin(r11, x0, I32X4_ADD);
                    let i111 = self.v_bin(r11, x1, I32X4_ADD);
                    let w000 = self.v_bin(w00, omz, F32X4_MUL);
                    let w100 = self.v_bin(w10, omz, F32X4_MUL);
                    let w010 = self.v_bin(w01, omz, F32X4_MUL);
                    let w110 = self.v_bin(w11, omz, F32X4_MUL);
                    let w001 = self.v_bin(w00, fz, F32X4_MUL);
                    let w101 = self.v_bin(w10, fz, F32X4_MUL);
                    let w011 = self.v_bin(w01, fz, F32X4_MUL);
                    let w111 = self.v_bin(w11, fz, F32X4_MUL);
                    self.emit_linear_corner(v, enc, i000, w000, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i100, w100, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i010, w010, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i110, w110, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i001, w001, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i101, w101, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i011, w011, &sums, is_uniform);
                    self.emit_linear_corner(v, enc, i111, w111, &sums, is_uniform);
                }
                _ => unreachable!("guarded by can_inline_linear"),
            }
            return sums;
        }

        let half = self.v128_splat_const(0.5f32.to_bits());
        let px = pv[0];
        let py = if pos_ty == Type::Float { half } else { pv[1] };
        let pz = if pos_ty == Type::Vec3 { pv[2] } else { half };

        let call_one = |s: &mut Self, lane: u8| {
            s.local_get(s.ctx);
            s.i32_const(input as i32);
            s.local_get(px);
            s.simd_op_lane(F32X4_EXTRACT_LANE, lane);
            s.local_get(py);
            s.simd_op_lane(F32X4_EXTRACT_LANE, lane);
            s.local_get(pz);
            s.simd_op_lane(F32X4_EXTRACT_LANE, lane);
            s.push_scratch_addr(s.linear_tmp_off);
            s.helper_call(
                "entelechy_jit_linear",
                &[Val::I32, Val::I32, Val::F32, Val::F32, Val::F32, Val::I32],
                None,
            );
        };

        if is_uniform {
            call_one(self, 0);
            (0..n)
                .map(|k| {
                    let dst = self.local(Val::V128);
                    self.push_scratch_addr(self.linear_tmp_off);
                    self.v128_load_align0(V128_LOAD32_SPLAT, (k * 4) as u32);
                    self.local_set(dst);
                    dst
                })
                .collect()
        } else {
            let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
            for &d in &out {
                self.local_get(self.zero_v);
                self.local_set(d);
            }
            for lane in 0..4u8 {
                call_one(self, lane);
                for (k, &d) in out.iter().enumerate() {
                    self.local_get(d);
                    self.push_scratch_addr(self.linear_tmp_off);
                    self.i32_load((k * 4) as u32);
                    self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                    self.local_set(d);
                }
            }
            out
        }
    }

    fn emit_subscript(
        &mut self,
        ty: Type,
        array: ValueId,
        index: ValueId,
        id: ValueId,
    ) -> Vec<u32> {
        let elem_lanes = layout::lanes(self.module, ty).len();
        let total_lanes = layout::lanes(self.module, self.types[array.0 as usize]).len();
        let count = (total_lanes / elem_lanes.max(1)).max(1);
        let idx_v = self.values[index.0 as usize][0];
        let last_v = self.v128_splat_const((count - 1) as u32);
        let lo = self.v_bin(idx_v, self.zero_v, I32X4_MAX_S);
        let clamped = self.v_bin(lo, last_v, I32X4_MIN_S);

        // Constant array in `frame` rodata!
        if let Some(&tbl_off) = self.const_array_offsets.get(&array.0) {
            let out: Vec<u32> = (0..elem_lanes).map(|_| self.local(Val::V128)).collect();
            if self.uniform[index.0 as usize] {
                let addr = self.local(Val::I32);
                self.push_frame_addr(tbl_off);
                self.local_get(clamped);
                self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
                self.i32_const((elem_lanes * 4) as i32);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                self.local_set(addr);
                for (k, &d) in out.iter().enumerate() {
                    self.local_get(addr);
                    self.v128_load_align0(V128_LOAD32_SPLAT, (k * 4) as u32);
                    self.local_set(d);
                }
            } else {
                for &d in &out {
                    self.local_get(self.zero_v);
                    self.local_set(d);
                }
                let addr = self.local(Val::I32);
                for lane in 0..4u8 {
                    self.push_frame_addr(tbl_off);
                    self.local_get(clamped);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                    self.i32_const((elem_lanes * 4) as i32);
                    self.byte(I32_MUL);
                    self.byte(I32_ADD);
                    self.local_set(addr);
                    for (k, &d) in out.iter().enumerate() {
                        self.local_get(d);
                        self.local_get(addr);
                        self.i32_load((k * 4) as u32);
                        self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                        self.local_set(d);
                    }
                }
            }
            if ty == Type::Bool && self.mask_bools[id.0 as usize] {
                return vec![self.v_bin(out[0], self.zero_v, I32X4_NE)];
            }
            return out;
        }

        // Dynamic array: store all v128 lanes to `subscript_off` (SoA layout: `lane_k` at `k*16 + lane*4`).
        let arr_vecs = self.values[array.0 as usize].clone();
        for (k, &v) in arr_vecs.iter().enumerate() {
            self.push_scratch_addr(self.subscript_off);
            self.local_get(v);
            self.v128_store((k * 16) as u32);
        }
        let out: Vec<u32> = (0..elem_lanes).map(|_| self.local(Val::V128)).collect();
        for &d in &out {
            self.local_get(self.zero_v);
            self.local_set(d);
        }
        let base_slot = self.local(Val::I32);
        for lane in 0..4u8 {
            // Element `e`, field `k`, SIMD lane `lane` lives at `subscript_off + (e * elem_lanes + k) * 16 + lane * 4`.
            self.push_scratch_addr(self.subscript_off);
            self.local_get(clamped);
            self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
            self.i32_const((elem_lanes * 16) as i32);
            self.byte(I32_MUL);
            self.byte(I32_ADD);
            self.local_set(base_slot);
            for (k, &d) in out.iter().enumerate() {
                self.local_get(d);
                self.local_get(base_slot);
                self.i32_load((k * 16 + usize::from(lane) * 4) as u32);
                self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                self.local_set(d);
            }
        }
        if ty == Type::Bool && self.mask_bools[id.0 as usize] {
            vec![self.v_bin(out[0], self.zero_v, I32X4_NE)]
        } else {
            out
        }
    }

    // -------------------------------------------------------------------------
    // Helper Call, If, Match, Loop
    // -------------------------------------------------------------------------

    fn emit_call(&mut self, id: ValueId, ty: Type, callee: usize, args: &[ValueId]) -> Vec<u32> {
        let fn_idx = self.vfn_indices[callee].expect("SIMD helper compiled");
        if self.any_trap {
            self.push_scratch_addr(self.call_trap_off);
            self.local_get(self.trap);
            self.v128_store(0);
        }
        if self.counts_work {
            self.push_scratch_addr(self.call_work_off);
            self.local_get(self.work);
            self.v128_store(0);
        }

        // Push args: (ctx, active, trap_ptr, work_ptr, ret_ptr, arg_lanes...)
        self.local_get(self.ctx);
        self.local_get(self.active);
        self.push_scratch_addr(self.call_trap_off);
        self.push_scratch_addr(self.call_work_off);
        self.push_scratch_addr(self.call_ret_off);
        for &a in args {
            let aty = self.types[a.0 as usize];
            let av = self.values[a.0 as usize].clone();
            if aty == Type::Bool {
                let b01 = self.as_bool01(a, av[0]);
                self.local_get(b01);
            } else {
                for v in av {
                    self.local_get(v);
                }
            }
        }
        self.byte(CALL);
        self.uleb(fn_idx);

        if self.any_trap {
            self.push_scratch_addr(self.call_trap_off);
            self.v128_load(0);
            self.local_set(self.trap);
        }
        if self.counts_work {
            self.push_scratch_addr(self.call_work_off);
            self.v128_load(0);
            self.local_set(self.work);
        }

        let n = layout::lanes(self.module, ty).len();
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let dst = self.local(Val::V128);
            self.push_scratch_addr(self.call_ret_off);
            self.v128_load((k * 16) as u32);
            self.local_set(dst);
            if ty == Type::Bool && k == 0 && self.mask_bools[id.0 as usize] {
                out.push(self.v_bin(dst, self.zero_v, I32X4_NE));
            } else {
                out.push(dst);
            }
        }
        out
    }

    fn emit_if(
        &mut self,
        id: ValueId,
        ty: Type,
        condition: ValueId,
        then: &Block,
        otherwise: &Block,
    ) -> Vec<u32> {
        let n = layout::lanes(self.module, ty).len();
        let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        let cond_v = self.values[condition.0 as usize][0];
        let want_mask = ty == Type::Bool && self.mask_bools[id.0 as usize];

        let normalize_res = |s: &mut Self, val_id: ValueId, v: u32, k: usize| -> u32 {
            if ty == Type::Bool && k == 0 {
                if want_mask {
                    s.as_mask(val_id, v)
                } else {
                    s.as_bool01(val_id, v)
                }
            } else {
                v
            }
        };

        // Uniform condition: single scalar branch, zero wasted work!
        if self.uniform[condition.0 as usize] {
            self.local_get(cond_v);
            self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
            self.byte(IF);
            self.byte(0x40);
            self.emit_block(&then.body);
            let tr = self.values[then.result.0 as usize].clone();
            for (k, (&d, &sv)) in out.iter().zip(&tr).enumerate() {
                let norm = normalize_res(self, then.result, sv, k);
                self.local_get(norm);
                self.local_set(d);
            }
            self.byte(ELSE);
            self.emit_block(&otherwise.body);
            let er = self.values[otherwise.result.0 as usize].clone();
            for (k, (&d, &sv)) in out.iter().zip(&er).enumerate() {
                let norm = normalize_res(self, otherwise.result, sv, k);
                self.local_get(norm);
                self.local_set(d);
            }
            self.byte(END);
            return out;
        }

        // Small pure divergent `If`: evaluate both sides branchlessly and blend
        // via `v128.bitselect`, skipping `v128.any_true` guards and active-mask saves.
        if scalar_if_is_select_safe(self.module, &then.body, &otherwise.body, self.types, false) {
            let cond_m = self.as_mask(condition, cond_v);
            self.emit_block(&then.body);
            let tr = self.values[then.result.0 as usize].clone();
            self.emit_block(&otherwise.body);
            let er = self.values[otherwise.result.0 as usize].clone();
            for k in 0..n {
                let tv = normalize_res(self, then.result, tr[k], k);
                let ev = normalize_res(self, otherwise.result, er[k], k);
                let blended = self.v_bitselect(tv, ev, cond_m);
                self.local_get(blended);
                self.local_set(out[k]);
            }
            return out;
        }

        // Divergent condition: guarded predicated execution + `v128.bitselect`!
        let cond_m = self.as_mask(condition, cond_v);
        let saved_active = self.local(Val::V128);
        self.local_get(self.active);
        self.local_set(saved_active);
        let saved_pred = self.predicated;
        self.predicated = true;

        let then_m = self.v_bin(saved_active, cond_m, V128_AND);
        let else_m = self.v_bin(saved_active, cond_m, V128_ANDNOT);

        let then_vals: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        for &tv in &then_vals {
            self.local_get(self.zero_v);
            self.local_set(tv);
        }
        let else_vals: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        for &ev in &else_vals {
            self.local_get(self.zero_v);
            self.local_set(ev);
        }

        self.local_get(then_m);
        self.simd_op(V128_ANY_TRUE);
        self.byte(IF);
        self.byte(0x40);
        self.local_get(then_m);
        self.local_set(self.active);
        self.emit_block(&then.body);
        let tr = self.values[then.result.0 as usize].clone();
        for (k, (&d, &sv)) in then_vals.iter().zip(&tr).enumerate() {
            let norm = normalize_res(self, then.result, sv, k);
            self.local_get(norm);
            self.local_set(d);
        }
        self.byte(END);

        self.local_get(else_m);
        self.simd_op(V128_ANY_TRUE);
        self.byte(IF);
        self.byte(0x40);
        self.local_get(else_m);
        self.local_set(self.active);
        self.emit_block(&otherwise.body);
        let er = self.values[otherwise.result.0 as usize].clone();
        for (k, (&d, &sv)) in else_vals.iter().zip(&er).enumerate() {
            let norm = normalize_res(self, otherwise.result, sv, k);
            self.local_get(norm);
            self.local_set(d);
        }
        self.byte(END);

        self.local_get(saved_active);
        self.local_set(self.active);
        self.predicated = saved_pred;

        for k in 0..n {
            let blended = self.v_bitselect(then_vals[k], else_vals[k], cond_m);
            self.local_get(blended);
            self.local_set(out[k]);
        }
        out
    }

    fn emit_match(
        &mut self,
        id: ValueId,
        ty: Type,
        scrutinee: ValueId,
        arms: &[(Vec<i32>, Block)],
        otherwise: &Block,
    ) -> Vec<u32> {
        let n = layout::lanes(self.module, ty).len();
        let scr_v = self.values[scrutinee.0 as usize][0];
        let want_mask = ty == Type::Bool && self.mask_bools[id.0 as usize];

        // Fast path: pure-constant dense `ConstMatchTable` rodata LUT!
        if let Some(tbl) = self.const_tables.get(&id.0) {
            let tbl_off = self.const_table_offsets[&id.0];
            let lo_v = self.v128_splat_const(tbl.lo as u32);
            let span_v = self.v128_splat_const(tbl.span as u32);
            let rel = self.v_bin(scr_v, lo_v, I32X4_SUB);
            let slot = self.v_bin(rel, span_v, I32X4_MIN_U);
            let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
            let stride = (tbl.nwords * 4) as i32;
            if self.uniform[scrutinee.0 as usize] {
                let addr = self.local(Val::I32);
                self.push_frame_addr(tbl_off);
                self.local_get(slot);
                self.simd_op_lane(I32X4_EXTRACT_LANE, 0);
                self.i32_const(stride);
                self.byte(I32_MUL);
                self.byte(I32_ADD);
                self.local_set(addr);
                for (k, &d) in out.iter().enumerate() {
                    self.local_get(addr);
                    self.v128_load_align0(V128_LOAD32_SPLAT, (k * 4) as u32);
                    self.local_set(d);
                }
            } else {
                for &d in &out {
                    self.local_get(self.zero_v);
                    self.local_set(d);
                }
                let addr = self.local(Val::I32);
                for lane in 0..4u8 {
                    self.push_frame_addr(tbl_off);
                    self.local_get(slot);
                    self.simd_op_lane(I32X4_EXTRACT_LANE, lane);
                    self.i32_const(stride);
                    self.byte(I32_MUL);
                    self.byte(I32_ADD);
                    self.local_set(addr);
                    for (k, &d) in out.iter().enumerate() {
                        self.local_get(d);
                        self.local_get(addr);
                        self.i32_load((k * 4) as u32);
                        self.simd_op_lane(I32X4_REPLACE_LANE, lane);
                        self.local_set(d);
                    }
                }
            }
            if want_mask {
                return vec![self.v_bin(out[0], self.zero_v, I32X4_NE)];
            }
            return out;
        }

        // General match: predicated arm masks with `v128.any_true` skip guards!
        let saved_active = self.local(Val::V128);
        self.local_get(self.active);
        self.local_set(saved_active);
        let saved_pred = self.predicated;
        self.predicated = true;

        let rem = self.local(Val::V128);
        self.local_get(saved_active);
        self.local_set(rem);

        let out: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        for &d in &out {
            self.local_get(self.zero_v);
            self.local_set(d);
        }

        for (patterns, arm) in arms {
            let mut pat_m: Option<u32> = None;
            for &p in patterns {
                let pv = self.v128_splat_const(p as u32);
                let eq = self.v_bin(scr_v, pv, I32X4_EQ);
                pat_m = Some(match pat_m {
                    None => eq,
                    Some(prev) => self.v_bin(prev, eq, V128_OR),
                });
            }
            let Some(pm) = pat_m else { continue };
            let arm_m = self.v_bin(rem, pm, V128_AND);
            let next_rem = self.v_bin(rem, arm_m, V128_ANDNOT);
            self.local_get(next_rem);
            self.local_set(rem);

            self.local_get(arm_m);
            self.simd_op(V128_ANY_TRUE);
            self.byte(IF);
            self.byte(0x40);
            self.local_get(arm_m);
            self.local_set(self.active);
            self.emit_block(&arm.body);
            let res = self.values[arm.result.0 as usize].clone();
            for (k, (&d, &sv)) in out.iter().zip(&res).enumerate() {
                let norm = if ty == Type::Bool && k == 0 {
                    if want_mask {
                        self.as_mask(arm.result, sv)
                    } else {
                        self.as_bool01(arm.result, sv)
                    }
                } else {
                    sv
                };
                let merged = self.v_bitselect(norm, d, arm_m);
                self.local_get(merged);
                self.local_set(d);
            }
            self.byte(END);
        }

        self.local_get(rem);
        self.simd_op(V128_ANY_TRUE);
        self.byte(IF);
        self.byte(0x40);
        self.local_get(rem);
        self.local_set(self.active);
        self.emit_block(&otherwise.body);
        let res = self.values[otherwise.result.0 as usize].clone();
        for (k, (&d, &sv)) in out.iter().zip(&res).enumerate() {
            let norm = if ty == Type::Bool && k == 0 {
                if want_mask {
                    self.as_mask(otherwise.result, sv)
                } else {
                    self.as_bool01(otherwise.result, sv)
                }
            } else {
                sv
            };
            let merged = self.v_bitselect(norm, d, rem);
            self.local_get(merged);
            self.local_set(d);
        }
        self.byte(END);

        self.local_get(saved_active);
        self.local_set(self.active);
        self.predicated = saved_pred;
        out
    }

    fn emit_each(&mut self, ty: Type, count: u32, body: &Block) -> Vec<u32> {
        let total_lanes = layout::lanes(self.module, ty).len();
        let elem_lanes = total_lanes / (count as usize).max(1);
        let slot_off = self.shared.reserve_scratch((total_lanes as u32) * 16);

        let idx_s = self.local(Val::I32);
        let idx_v = self.local(Val::V128);
        self.i32_const(0);
        self.local_set(idx_s);

        let outer_carried = self
            .loops
            .last()
            .map(|(c, _)| c.clone())
            .unwrap_or_default();
        self.loops.push((outer_carried, idx_v));

        let dst_ptr = self.local(Val::I32);
        self.push_scratch_addr(slot_off);
        self.local_set(dst_ptr);

        self.byte(LOOP);
        self.byte(0x40);
        {
            self.local_get(idx_s);
            self.simd_op(I32X4_SPLAT);
            self.local_set(idx_v);

            self.emit_block(&body.body);
            let elem_ty = self.types[body.result.0 as usize];
            let elem_vals = self.values[body.result.0 as usize].clone();
            for (k, &ev) in elem_vals.iter().enumerate() {
                let stored = if elem_ty == Type::Bool && k == 0 {
                    self.as_bool01(body.result, ev)
                } else {
                    ev
                };
                self.local_get(dst_ptr);
                self.local_get(stored);
                self.v128_store((k * 16) as u32);
            }

            self.local_get(dst_ptr);
            self.i32_const((elem_lanes * 16) as i32);
            self.byte(I32_ADD);
            self.local_set(dst_ptr);

            self.local_get(idx_s);
            self.i32_const(1);
            self.byte(I32_ADD);
            self.local_set(idx_s);

            self.local_get(idx_s);
            self.i32_const(count as i32);
            self.byte(I32_LT_U);
            self.byte(BR_IF);
            self.uleb(0);
        }
        self.byte(END);
        self.loops.pop();

        (0..total_lanes)
            .map(|k| {
                let v = self.local(Val::V128);
                self.push_scratch_addr(slot_off);
                self.v128_load((k * 16) as u32);
                self.local_set(v);
                v
            })
            .collect()
    }

    fn emit_loop(
        &mut self,
        id: ValueId,
        count: u32,
        bound: Option<ValueId>,
        init: ValueId,
        body: &Block,
        until: Option<&Block>,
    ) -> Vec<u32> {
        let carried_ty = self.types[init.0 as usize];
        let init_vals = self.values[init.0 as usize].clone();
        let n = init_vals.len();
        let cur: Vec<u32> = (0..n).map(|_| self.local(Val::V128)).collect();
        for (k, (&c, &iv)) in cur.iter().zip(&init_vals).enumerate() {
            let v = if carried_ty == Type::Bool && k == 0 {
                self.as_bool01(init, iv)
            } else {
                iv
            };
            self.local_get(v);
            self.local_set(c);
        }

        let idx_v = self.local(Val::V128);
        self.local_get(self.zero_v);
        self.local_set(idx_v);

        let ran_v = self.local(Val::V128);
        self.local_get(self.zero_v);
        self.local_set(ran_v);

        let count_v = self.v128_splat_const(count);
        let limit_v = match bound {
            Some(b) => {
                let bv = self.values[b.0 as usize][0];
                let lo = self.v_bin(bv, self.zero_v, I32X4_MAX_S);
                self.v_bin(lo, count_v, I32X4_MIN_S)
            }
            None => count_v,
        };

        let saved_active = self.local(Val::V128);
        self.local_get(self.active);
        self.local_set(saved_active);
        let saved_pred = self.predicated;

        let loop_active = self.local(Val::V128);
        self.local_get(saved_active);
        self.local_set(loop_active);

        let uniform_loop =
            until.is_none() && bound.is_none_or(|b| self.uniform[b.0 as usize]) && !saved_pred;
        if !uniform_loop {
            self.predicated = true;
        }

        self.loops.push((cur.clone(), idx_v));

        self.byte(BLOCK);
        self.byte(0x40);
        self.byte(LOOP);
        self.byte(0x40);
        {
            let within = self.v_bin(idx_v, limit_v, I32X4_LT_S);
            let m = self.v_bin(loop_active, within, V128_AND);
            self.local_get(m);
            self.local_set(loop_active);

            // Exit when no lanes remain active!
            self.local_get(loop_active);
            self.simd_op(V128_ANY_TRUE);
            self.byte(I32_EQZ);
            self.byte(BR_IF);
            self.uleb(1);

            self.local_get(loop_active);
            self.local_set(self.active);

            // Evaluate `until` before body; lanes where `until` is true exit the loop.
            if let Some(u_block) = until {
                self.emit_block(&u_block.body);
                let uv = self.values[u_block.result.0 as usize][0];
                let stop_m = self.as_mask(u_block.result, uv);
                let keep = self.v_bin(loop_active, stop_m, V128_ANDNOT);
                self.local_get(keep);
                self.local_set(loop_active);
                self.local_get(loop_active);
                self.simd_op(V128_ANY_TRUE);
                self.byte(I32_EQZ);
                self.byte(BR_IF);
                self.uleb(1);
                self.local_get(loop_active);
                self.local_set(self.active);
            }

            self.emit_block(&body.body);
            let next_vals = self.values[body.result.0 as usize].clone();
            for (k, (&c, &nv)) in cur.iter().zip(&next_vals).enumerate() {
                let norm = if carried_ty == Type::Bool && k == 0 {
                    self.as_bool01(body.result, nv)
                } else {
                    nv
                };
                if uniform_loop {
                    self.local_get(norm);
                    self.local_set(c);
                } else {
                    let blended = self.v_bitselect(norm, c, loop_active);
                    self.local_get(blended);
                    self.local_set(c);
                }
            }

            // Advance `ran` and `idx`: subtracting `loop_active` (-1) adds +1 per active lane!
            let next_ran = self.v_bin(ran_v, loop_active, I32X4_SUB);
            self.local_get(next_ran);
            self.local_set(ran_v);
            let next_idx = self.v_bin(idx_v, self.ones_v, I32X4_ADD);
            self.local_get(next_idx);
            self.local_set(idx_v);

            // Exit loop early if a speculative trap (overflow/div0/work Look) already triggered.
            if self.any_trap {
                self.local_get(self.trap);
                self.simd_op(V128_ANY_TRUE);
                self.byte(BR_IF);
                self.uleb(1);
            }

            self.byte(BR);
            self.uleb(0);
        }
        self.byte(END);
        self.byte(END);

        self.loops.pop();
        self.local_get(saved_active);
        self.local_set(self.active);
        self.predicated = saved_pred;
        self.loop_ran.insert(id.0, ran_v);

        if carried_ty == Type::Bool && self.mask_bools[id.0 as usize] {
            vec![self.v_bin(cur[0], self.zero_v, I32X4_NE)]
        } else {
            cur
        }
    }
}

fn unary_math_names(intrinsic: Intrinsic) -> (&'static str, &'static str) {
    match intrinsic {
        Intrinsic::Sin => ("entelechy_jit_sinf", "entelechy_jit_sin4f"),
        Intrinsic::Cos => ("entelechy_jit_cosf", "entelechy_jit_cos4f"),
        Intrinsic::Tan => ("entelechy_jit_tanf", "entelechy_jit_tan4f"),
        Intrinsic::Asin => ("entelechy_jit_asinf", "entelechy_jit_asin4f"),
        Intrinsic::Acos => ("entelechy_jit_acosf", "entelechy_jit_acos4f"),
        Intrinsic::Atan => ("entelechy_jit_atanf", "entelechy_jit_atan4f"),
        Intrinsic::Exp => ("entelechy_jit_expf", "entelechy_jit_exp4f"),
        Intrinsic::Log => ("entelechy_jit_logf", "entelechy_jit_log4f"),
        Intrinsic::Exp2 => ("entelechy_jit_exp2f", "entelechy_jit_exp2_4f"),
        Intrinsic::Log2 => ("entelechy_jit_log2f", "entelechy_jit_log2_4f"),
        Intrinsic::Sinh => ("entelechy_jit_sinhf", "entelechy_jit_sinh4f"),
        Intrinsic::Cosh => ("entelechy_jit_coshf", "entelechy_jit_cosh4f"),
        _ => ("entelechy_jit_tanhf", "entelechy_jit_tanh4f"),
    }
}
