//! First-party 4-wide SPMD NEON (`4S` / `16B`) native compiler for `Mode::Map`.
//!
//! Emits a `SimdEntry` (`fn(*mut Ctx, u32, u32, u32, u32, *mut u32) -> u32`)
//! and any called 4-wide NEON helper functions directly into the module's
//! [`Asm`] buffer. Evaluates 4 horizontally adjacent elements per iteration
//! using direct-register 128-bit ARM64 NEON (`V0..V27`):
//!
//! - Zero-copy SSA aliasing (`Op::Carried`, `Op::Extract`, non-converting
//!   `Op::Construct`) and multi-lane `VLoc::Const32` literals;
//! - Hardware `LD1..LD4`/`ST1..ST4` de-interleaving loads/stores for both
//!   `Op::Sample` and runtime-contiguous `Op::At` / inline 2D `Op::AtLinear`;
//! - Speculative 4-lane integer fault tracking (`SQADD`/`SQSUB`/`SMULL`/`SDIV`
//!   -> `trap_v4`) with exact clean bailout to scalar replay on fault;
//! - Predicated `active_mask` control flow with coherent `UMAXV` branch/arm
//!   skipping (`Op::If`, non-const `Op::Match`, `Op::Loop` fixed & `bound`/`until`);
//! - 4-wide NEON helper functions (`Op::Call` / `Op::Arg`), 4-lane batch
//!   transcendentals, exact per-quad work accounting, and `ConstMatchTable` LUTs.

mod arith;
mod control;
mod memory;
mod regalloc;

use std::collections::{HashMap, HashSet};

use entelechy_abi::Type;
use entelechy_ir::{Function, Instruction, Module, Op, UnaryOp, Validated};

use super::asm::{Asm, Cond, Label, Reg, VReg};
use crate::layout::{self, ConstMatchTable, field_offset, holds_wide};
use crate::native::analysis::{
    RowInvariantPlan, collect_called_fns, collect_const_fn_words, collect_row_invariant,
    find_divergent_wide_loop, pure_row_inv_functions,
};
use crate::native::simd_common::{
    CoalesceKind, FnMeta, SimdFnKind, SimdLoopSlots, SimdView, analyze_function,
};
use crate::offsets;
use regalloc::{VRegPlan, allocate_vregs};

/// Diagnostic summary of whether 4-wide NEON SIMD was emitted for a module.
#[derive(Clone, Debug)]
pub(crate) struct NativeSimdOutcome {
    pub(crate) loss: Option<&'static str>,
    pub(crate) pass: &'static str,
    pub(crate) reason: String,
    pub(crate) elided_checks_extra: Option<usize>,
}

impl NativeSimdOutcome {
    pub(crate) fn accepted() -> Self {
        Self {
            loss: None,
            pass: "native.neon_4wide",
            reason: "compiled 4-wide AArch64 NEON SPMD entry".to_owned(),
            elided_checks_extra: None,
        }
    }

    pub(crate) fn not_map() -> Self {
        Self {
            loss: None,
            pass: "native.scalar",
            reason: "non-Map mode uses scalar native AArch64 code".to_owned(),
            elided_checks_extra: None,
        }
    }

    fn declined(loss: &'static str, reason: impl Into<String>) -> Self {
        Self {
            loss: Some(loss),
            pass: "native.neon_4wide",
            reason: reason.into(),
            elided_checks_extra: None,
        }
    }
}

/// Where one 4-wide (`4 x 32-bit`) vector lane lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VLoc {
    /// Physical 128-bit NEON register (`V0..V27`).
    Reg(VReg),
    /// 16-byte-aligned SP-relative stack slot (`[SP, #off]`).
    Stack(i32),
    /// Compile-time uniform 32-bit scalar constant broadcast on demand (0 regs/stack).
    Const32(u32),
}

/// Attempts to emit a 4-wide NEON `SimdEntry` (plus any called 4-wide helper
/// functions) for `module` into `asm`.
pub(crate) fn compile_simd_into(
    asm: &mut Asm,
    module: &Validated,
    safety: &entelechy_ir::proof::SafetyFacts,
) -> (Option<usize>, NativeSimdOutcome) {
    // Reject modules with 64-bit ports or params up front.
    for port in module
        .manifest
        .inputs
        .iter()
        .chain(&module.manifest.outputs)
    {
        if holds_wide(module, port.element()) {
            return (
                None,
                NativeSimdOutcome::declined("simd_wide_port", "64-bit port uses scalar path"),
            );
        }
    }
    for param in &module.manifest.params {
        if holds_wide(module, param.ty) {
            return (
                None,
                NativeSimdOutcome::declined("simd_wide_param", "64-bit param uses scalar path"),
            );
        }
    }

    // Collect transitively called helpers from `module.entry`.
    let mut called_fns = HashSet::new();
    collect_called_fns(module, &module.entry.body, &mut called_fns);

    // Check profitability gate: long-tail divergent `until` loops carrying wide structs
    // suffer lockstep stalls and heavy NEON spill pressure; keep scalar.
    for &idx in &called_fns {
        if let Some((count, words)) = find_divergent_wide_loop(module, &module.functions[idx].body)
        {
            return (
                None,
                NativeSimdOutcome::declined(
                    "simd_divergent_wide_loop",
                    format!("divergent loop (count {count}, {words}-word carry) kept scalar"),
                ),
            );
        }
    }
    if let Some((count, words)) = find_divergent_wide_loop(module, &module.entry.body) {
        return (
            None,
            NativeSimdOutcome::declined(
                "simd_divergent_wide_loop",
                format!("divergent loop (count {count}, {words}-word carry) kept scalar"),
            ),
        );
    }

    let pure_fns = pure_row_inv_functions(module, safety);
    let const_fn_words = collect_const_fn_words(module);

    // Analyze every called helper first, then `module.entry`.
    let mut helper_metas: Vec<Option<FnMeta>> = (0..module.functions.len()).map(|_| None).collect();
    let mut any_trap = false;

    for (idx, slot) in helper_metas.iter_mut().enumerate() {
        if !called_fns.contains(&idx) {
            continue;
        }
        let func = &module.functions[idx];
        if func.args.iter().any(|&t| holds_wide(module, t))
            || holds_wide(module, func.result_type())
        {
            return (
                None,
                NativeSimdOutcome::declined("simd_wide_helper", "64-bit helper uses scalar path"),
            );
        }
        let arg_lanes: usize = func
            .args
            .iter()
            .map(|&t| layout::lanes(module, t).len())
            .sum();
        if arg_lanes > 48 {
            return (
                None,
                NativeSimdOutcome::declined("simd_wide_helper", "helper exceeds SIMD arg budget"),
            );
        }
        match analyze_function(module, func, &safety.functions[idx], &pure_fns, true) {
            Ok(meta) => {
                any_trap |= meta.has_trap;
                *slot = Some(meta);
            }
            Err((loss, why)) => return (None, NativeSimdOutcome::declined(loss, why)),
        }
    }

    let mut entry_meta =
        match analyze_function(module, &module.entry, &safety.entry, &pure_fns, false) {
            Ok(m) => m,
            Err((loss, why)) => return (None, NativeSimdOutcome::declined(loss, why)),
        };
    if module
        .entry
        .results
        .iter()
        .any(|r| holds_wide(module, entry_meta.types[r.0 as usize]))
    {
        return (
            None,
            NativeSimdOutcome::declined("simd_wide_result", "64-bit entry result uses scalar path"),
        );
    }
    any_trap |= entry_meta.has_trap || (module.counts_work() && !called_fns.is_empty());

    let entry_row_inv = collect_row_invariant(
        module,
        &module.entry,
        &safety.entry,
        &entry_meta.global_safe_arith,
        &entry_meta.global_safe_div,
        &pure_fns,
        &entry_meta.types,
        96,
    );

    // Pre-check estimated stack frames before mutating `asm`!
    let mut helper_plans: Vec<Option<VRegPlan>> =
        (0..module.functions.len()).map(|_| None).collect();
    let mut max_helper_frame = 0u32;
    for idx in 0..module.functions.len() {
        let Some(meta) = &helper_metas[idx] else {
            continue;
        };
        let plan = allocate_vregs(
            module,
            &module.functions[idx],
            &meta.types,
            &meta.uniform,
            &meta.global_safe_arith,
            &const_fn_words,
            &meta.const_tables,
            None,
            any_trap,
        );
        let est = estimate_frame(
            meta,
            &plan,
            SimdFnKind::Helper(idx),
            any_trap,
            module.counts_work(),
        );
        if est > 64 * 1024 {
            return (
                None,
                NativeSimdOutcome::declined(
                    "simd_frame_budget",
                    format!("4-wide NEON helper frame ({est} B) exceeded budget"),
                ),
            );
        }
        max_helper_frame = max_helper_frame.max(est);
        helper_plans[idx] = Some(plan);
    }

    let entry_plan = allocate_vregs(
        module,
        &module.entry,
        &entry_meta.types,
        &entry_meta.uniform,
        &entry_meta.global_safe_arith,
        &const_fn_words,
        &entry_meta.const_tables,
        Some(&entry_row_inv),
        any_trap,
    );
    let entry_est = estimate_frame(
        &entry_meta,
        &entry_plan,
        SimdFnKind::Entry,
        any_trap,
        module.counts_work(),
    );
    if (entry_est + max_helper_frame) as usize > crate::frame::MAX_FRAME_BYTES / 2 {
        return (
            None,
            NativeSimdOutcome::declined(
                "simd_frame_budget",
                format!("4-wide NEON frame ({entry_est} B) exceeded budget"),
            ),
        );
    }

    // All eligibility and frame checks passed! Now emit helper vfns and entry into `asm`.
    let vfn_labels: Vec<Label> = (0..module.functions.len()).map(|_| asm.label()).collect();
    let mut rodata_tables: Vec<(Label, Vec<u32>)> = Vec::new();

    for idx in 0..module.functions.len() {
        let (Some(mut meta), Some(plan)) = (helper_metas[idx].take(), helper_plans[idx].take())
        else {
            continue;
        };
        asm.align(16);
        asm.bind(vfn_labels[idx]);
        emit_simd_function(
            asm,
            module,
            &module.functions[idx],
            &safety.functions[idx],
            SimdFnKind::Helper(idx),
            &mut meta,
            &plan,
            &pure_fns,
            None,
            any_trap,
            &vfn_labels,
            &mut rodata_tables,
        );
    }

    asm.align(16);
    let entry_off = asm.pos();
    emit_simd_function(
        asm,
        module,
        &module.entry,
        &safety.entry,
        SimdFnKind::Entry,
        &mut entry_meta,
        &entry_plan,
        &pure_fns,
        Some(&entry_row_inv),
        any_trap,
        &vfn_labels,
        &mut rodata_tables,
    );

    for (lbl, words) in rodata_tables {
        asm.align(8);
        asm.bind(lbl);
        for w in words {
            asm.emit_u32(w);
        }
    }

    (Some(entry_off), NativeSimdOutcome::accepted())
}

fn estimate_frame(
    meta: &FnMeta,
    plan: &VRegPlan,
    kind: SimdFnKind,
    any_trap: bool,
    counts_work: bool,
) -> u32 {
    let mut bytes = (plan.stack_bytes + 15) & !15;
    bytes += 128; // math_a, math_b, ramp, all_ones, trap, work, init_active, x/y/z coords
    bytes += (meta.max_cf_depth as u32) * 48;
    if meta.has_inline_linear_2d {
        bytes += 272;
    }
    if meta.max_fallback_linear_words > 0 {
        bytes += ((meta.max_fallback_linear_words as u32 * 4).max(16) + 15) & !15;
        bytes += 48;
    }
    bytes += (meta.max_call_arg_lanes as u32) * 16;
    bytes += (meta.max_call_ret_lanes as u32) * 16;
    bytes += (meta.max_loop_carried_lanes as u32) * 16;
    bytes += (meta.max_subscript_lanes as u32) * 16;
    bytes += (meta.loop_ids.len() as u32) * 80;
    bytes += (meta.read_inputs.len() as u32) * 48;
    bytes += (plan.max_ext_live as u32) * 16;
    if kind == SimdFnKind::Entry {
        bytes += 96;
    }
    if any_trap || counts_work {
        bytes += 32;
    }
    bytes + 256
}

#[allow(clippy::too_many_arguments)]
fn emit_simd_function(
    asm: &mut Asm,
    module: &Module,
    func: &Function,
    safety: &entelechy_ir::proof::FunctionSafety,
    kind: SimdFnKind,
    meta: &mut FnMeta,
    plan: &VRegPlan,
    pure_fns: &[bool],
    row_inv: Option<&RowInvariantPlan>,
    any_trap: bool,
    vfn_labels: &[Label],
    rodata_tables: &mut Vec<(Label, Vec<u32>)>,
) {
    let counts_work = module.counts_work();
    let budget = module.manifest.budget;
    let is_entry = kind == SimdFnKind::Entry;

    let mut cursor = (plan.stack_bytes + 15) & !15;
    let mut alloc16 = |bytes: u32| -> i32 {
        cursor = (cursor + 15) & !15;
        let off = cursor as i32;
        cursor += (bytes + 15) & !15;
        off
    };

    let math_a_off = alloc16(16);
    let math_b_off = alloc16(16);
    let ramp_vec_off = alloc16(16);
    let all_ones_off = alloc16(16);
    let trap_vec_off = alloc16(16);
    let work_vec_off = alloc16(16);
    let init_active_off = alloc16(16);

    let mask_stack_base = if meta.max_cf_depth > 0 {
        alloc16((meta.max_cf_depth as u32) * 48)
    } else {
        all_ones_off
    };
    let linear_2d_off = if meta.has_inline_linear_2d {
        alloc16(17 * 16)
    } else {
        math_a_off
    };
    let linear_tmp_off = if meta.max_fallback_linear_words > 0 {
        alloc16((meta.max_fallback_linear_words as u32 * 4).max(16))
    } else {
        math_a_off
    };
    let linear_save_x_off = alloc16(16);
    let linear_save_y_off = alloc16(16);
    let linear_save_z_off = alloc16(16);

    let call_arg_off = if meta.max_call_arg_lanes > 0 {
        alloc16((meta.max_call_arg_lanes as u32) * 16)
    } else {
        math_a_off
    };
    let call_ret_off = if meta.max_call_ret_lanes > 0 {
        alloc16((meta.max_call_ret_lanes as u32) * 16)
    } else {
        math_a_off
    };
    let loop_stage_off = if meta.max_loop_carried_lanes > 1 {
        alloc16((meta.max_loop_carried_lanes as u32) * 16)
    } else {
        math_a_off
    };
    let subscript_slot_off = if meta.max_subscript_lanes > 0 {
        alloc16((meta.max_subscript_lanes as u32) * 16)
    } else {
        math_a_off
    };
    let ext_save_off = if plan.max_ext_live > 0 {
        alloc16((plan.max_ext_live as u32) * 16)
    } else {
        math_a_off
    };

    let x_vec_off = alloc16(16);
    let y_vec_off = alloc16(16);
    let z_vec_off = alloc16(16);
    let coord_x_off = alloc16(16);
    let coord_y_off = alloc16(16);
    let coord_z_off = alloc16(16);

    let call_active_off = alloc16(16);
    let mut loop_slots: HashMap<u32, SimdLoopSlots> = HashMap::new();
    for &lid in &meta.loop_ids {
        let idx_scalar_off = alloc16(16);
        let limit_scalar_off = alloc16(16);
        loop_slots.insert(
            lid,
            SimdLoopSlots {
                idx_scalar_off,
                limit_scalar_off,
            },
        );
    }

    let mut views: Vec<Option<SimdView>> = vec![None; module.manifest.inputs.len()];
    for (i, slot) in views.iter_mut().enumerate() {
        if meta.read_inputs.contains(&(i as u32)) {
            let base = alloc16(48);
            *slot = Some(SimdView {
                words_off: base,
                element_off: base + 8,
                width_off: base + 12,
                height_off: base + 16,
                last_x_off: base + 20,
                last_y_off: base + 24,
                last_z_off: base + 28,
                count_off: base + 32,
                row_off: base + 36,
                stencil_excl_off: base + 40,
            });
        }
    }

    // Entry saves X19..X25 (`ctx, views, params, out_ptr, x_cur, quads_rem, total_quads`),
    // plus `X26, X27` for register-promoted loop scalar counters when loops are present.
    // Helper saves X23..X26 (`arg_buf, ret_buf, trap_ptr, work_ptr`), plus `X27` for loops.
    let has_loops = !meta.loop_ids.is_empty();
    let saved_gprs: &[Reg] = if is_entry {
        if has_loops {
            &[
                Reg::X19,
                Reg::X20,
                Reg::X21,
                Reg::X22,
                Reg::X23,
                Reg::X24,
                Reg::X25,
                Reg::X26,
                Reg::X27,
            ]
        } else {
            &[
                Reg::X19,
                Reg::X20,
                Reg::X21,
                Reg::X22,
                Reg::X23,
                Reg::X24,
                Reg::X25,
            ]
        }
    } else if has_loops {
        &[Reg::X23, Reg::X24, Reg::X25, Reg::X26, Reg::X27]
    } else {
        &[Reg::X23, Reg::X24, Reg::X25, Reg::X26]
    };
    let loop_idx_gprs: &'static [Reg] = if !has_loops {
        &[]
    } else if is_entry {
        &[Reg::X26, Reg::X27]
    } else {
        &[Reg::X27]
    };

    let gpr_save_bytes = (saved_gprs.len().div_ceil(2) * 16) as u32;
    let fpr_save_bytes = if is_entry {
        (plan.used_d_callee.len().div_ceil(2) * 16) as u32
    } else {
        (plan.used_q_callee.len() * 16) as u32
    };
    let save_base = (cursor + 15) & !15;
    let fp_lr_off = save_base + gpr_save_bytes + fpr_save_bytes;
    let frame_size = (fp_lr_off + 16 + 15) & !15;

    if is_entry {
        let do_run = asm.label();
        asm.cmp_imm(false, Reg::X4, 4);
        asm.b_cond(Cond::Hs, do_run);
        asm.mov_imm32(Reg::X0, 0);
        asm.ret();
        asm.bind(do_run);
    }

    // Prologue with 4 KiB stack probing when frame > 4096 bytes.
    if frame_size <= 4096 {
        asm.add_signed_imm(true, Reg::SP, Reg::SP, -(frame_size as i64), Reg::X16);
    } else {
        let pages = frame_size / 4096;
        let rem = frame_size % 4096;
        asm.mov_imm32(Reg::X16, pages);
        let probe = asm.label();
        asm.bind(probe);
        asm.sub_imm_lsl12(true, Reg::SP, Reg::SP, 1);
        asm.str(true, Reg::XZR, Reg::SP, 0);
        asm.sub_imm(false, Reg::X16, Reg::X16, 1);
        asm.cbnz(false, Reg::X16, probe);
        if rem > 0 {
            asm.add_signed_imm(true, Reg::SP, Reg::SP, -(rem as i64), Reg::X16);
        }
    }
    if fp_lr_off <= 504 {
        asm.stp_x(Reg::FP, Reg::LR, Reg::SP, fp_lr_off as i32);
        asm.add_signed_imm(true, Reg::FP, Reg::SP, i64::from(fp_lr_off), Reg::X16);
    } else {
        asm.add_signed_imm(true, Reg::X17, Reg::SP, i64::from(fp_lr_off), Reg::X16);
        asm.stp_x(Reg::FP, Reg::LR, Reg::X17, 0);
        asm.mov(true, Reg::FP, Reg::X17);
    }
    let mut off = save_base as i32;
    for pair in saved_gprs.chunks(2) {
        if off <= 504 && pair.len() == 2 {
            asm.stp_x(pair[0], pair[1], Reg::SP, off);
        } else {
            asm.str(true, pair[0], Reg::SP, off);
            if pair.len() == 2 {
                asm.str(true, pair[1], Reg::SP, off + 8);
            }
        }
        off += 16;
    }
    if is_entry {
        for pair in plan.used_d_callee.chunks(2) {
            if off <= 504 && pair.len() == 2 {
                asm.stp_d(pair[0], pair[1], Reg::SP, off);
            } else {
                asm.str_fp(true, pair[0], Reg::SP, off);
                if pair.len() == 2 {
                    asm.str_fp(true, pair[1], Reg::SP, off + 8);
                }
            }
            off += 16;
        }
    } else {
        asm.save_q_regs(&plan.used_q_callee, Reg::SP, off);
    }

    // Initialize `[0, 1, 2, 3]` ramp and `[0xFFFF_FFFF; 4]` all-ones once per invocation.
    asm.vdup_4s_w(VReg::V28, Reg::XZR);
    asm.mov_imm32(Reg::X6, 1);
    asm.vins_s_w(VReg::V28, 1, Reg::X6);
    asm.mov_imm32(Reg::X6, 2);
    asm.vins_s_w(VReg::V28, 2, Reg::X6);
    asm.mov_imm32(Reg::X6, 3);
    asm.vins_s_w(VReg::V28, 3, Reg::X6);
    asm.str_q(VReg::V28, Reg::SP, ramp_vec_off);

    asm.mov_imm32(Reg::X6, 0xFFFF_FFFF);
    asm.vdup_4s_w(VReg::V28, Reg::X6);
    asm.str_q(VReg::V28, Reg::SP, all_ones_off);

    let mut arg_lane_offsets = Vec::new();
    let bail_lbl = asm.label();
    let loop_hdr = asm.label();

    if is_entry {
        asm.mov(true, Reg::X19, Reg::X0);
        asm.ldr(true, Reg::X20, Reg::X19, offsets::VIEWS);
        asm.ldr(true, Reg::X21, Reg::X19, offsets::PARAMS);
        asm.mov(true, Reg::X22, Reg::X5);
        asm.mov(false, Reg::X23, Reg::X1);
        asm.lsr_imm(false, Reg::X24, Reg::X4, 2);
        asm.mov(false, Reg::X25, Reg::X24);

        asm.vdup_4s_w(VReg::V28, Reg::X2);
        asm.str_q(VReg::V28, Reg::SP, y_vec_off);
        asm.vucvtf_4s(VReg::V28, VReg::V28);
        asm.str_q(VReg::V28, Reg::SP, coord_y_off);

        asm.vdup_4s_w(VReg::V28, Reg::X3);
        asm.str_q(VReg::V28, Reg::SP, z_vec_off);
        asm.vucvtf_4s(VReg::V28, VReg::V28);
        asm.str_q(VReg::V28, Reg::SP, coord_z_off);

        for (i, slot) in views.iter().enumerate() {
            let Some(v) = slot else { continue };
            let v_off = (i as i64) * offsets::VIEW_SIZE;
            asm.add_signed_imm(true, Reg::X6, Reg::X20, v_off, Reg::X16);
            asm.ldr(true, Reg::X7, Reg::X6, offsets::VIEW_WORDS);
            asm.ldr(false, Reg::X8, Reg::X6, offsets::VIEW_BYTES);
            asm.ldr(false, Reg::X9, Reg::X6, offsets::VIEW_WIDTH);
            asm.ldr(false, Reg::X10, Reg::X6, offsets::VIEW_HEIGHT);
            asm.ldr(false, Reg::X11, Reg::X6, offsets::VIEW_DEPTH);
            asm.ldr(false, Reg::X12, Reg::X6, offsets::VIEW_COUNT);

            asm.str(true, Reg::X7, Reg::SP, v.words_off);
            asm.str(false, Reg::X8, Reg::SP, v.element_off);
            asm.str(false, Reg::X9, Reg::SP, v.width_off);
            asm.str(false, Reg::X10, Reg::SP, v.height_off);
            asm.str(false, Reg::X12, Reg::SP, v.count_off);

            asm.sub_imm(false, Reg::X13, Reg::X9, 1);
            asm.sub_imm(false, Reg::X14, Reg::X10, 1);
            asm.sub_imm(false, Reg::X15, Reg::X11, 1);
            asm.str(false, Reg::X13, Reg::SP, v.last_x_off);
            asm.str(false, Reg::X14, Reg::SP, v.last_y_off);
            asm.str(false, Reg::X15, Reg::SP, v.last_z_off);

            // Stencil fast-path upper bound: `(last_x >= 3 && last_x < 2^23 && last_y < 2^23) ? (last_x - 2) : 0`.
            asm.sub_imm(false, Reg::X6, Reg::X13, 3);
            asm.mov_imm32(Reg::X7, 8_388_605);
            asm.cmp(false, Reg::X6, Reg::X7);
            asm.sub_imm(false, Reg::X8, Reg::X13, 2);
            asm.csel(false, Reg::X8, Reg::X8, Reg::XZR, Cond::Lo);
            asm.mov_imm32(Reg::X7, 8_388_608);
            asm.cmp(false, Reg::X14, Reg::X7);
            asm.csel(false, Reg::X8, Reg::X8, Reg::XZR, Cond::Lo);
            asm.str(false, Reg::X8, Reg::SP, v.stencil_excl_off);

            asm.cmp(false, Reg::X3, Reg::X15);
            asm.csel(false, Reg::X15, Reg::X3, Reg::X15, Cond::Lo);
            asm.cmp(false, Reg::X2, Reg::X14);
            asm.csel(false, Reg::X14, Reg::X2, Reg::X14, Cond::Lo);
            asm.madd(false, Reg::X14, Reg::X15, Reg::X10, Reg::X14);
            asm.mul(false, Reg::X14, Reg::X14, Reg::X9);
            asm.str(false, Reg::X14, Reg::SP, v.row_off);
        }

        // Initial `[x0, x0+1, x0+2, x0+3]`.
        asm.vdup_4s_w(VReg::V28, Reg::X23);
        asm.ldr_q(VReg::V29, Reg::SP, ramp_vec_off);
        asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
        asm.str_q(VReg::V28, Reg::SP, x_vec_off);

        // Zero `V27`/`work_vec_off` before any hoisted preamble helper calls.
        if any_trap {
            asm.vdup_4s_w(VReg::V27, Reg::XZR);
        }
        if counts_work {
            asm.vdup_4s_w(VReg::V28, Reg::XZR);
            asm.str_q(VReg::V28, Reg::SP, work_vec_off);
        }
    } else {
        // Helper ABI: X0=arg_buf, X1=ret_buf, X2=active_ptr, X3=trap_ptr, X4=work_ptr.
        asm.mov(true, Reg::X23, Reg::X0);
        asm.mov(true, Reg::X24, Reg::X1);
        asm.mov(true, Reg::X25, Reg::X3);
        asm.mov(true, Reg::X26, Reg::X4);

        asm.ldr_q(VReg::V28, Reg::X2, 0);
        asm.str_q(VReg::V28, Reg::SP, init_active_off);
        if any_trap {
            asm.vdup_4s_w(VReg::V27, Reg::XZR);
        }
        if counts_work {
            asm.ldr_q(VReg::V28, Reg::X26, 0);
            asm.str_q(VReg::V28, Reg::SP, work_vec_off);
        }

        let mut cur_arg_off = 0i32;
        for &arg_ty in &func.args {
            arg_lane_offsets.push(cur_arg_off);
            cur_arg_off += (layout::lanes(module, arg_ty).len() as i32) * 16;
        }

        for (i, slot) in views.iter().enumerate() {
            let Some(v) = slot else { continue };
            let v_off = (i as i64) * offsets::VIEW_SIZE;
            asm.add_signed_imm(true, Reg::X6, Reg::X20, v_off, Reg::X16);
            asm.ldr(true, Reg::X7, Reg::X6, offsets::VIEW_WORDS);
            asm.ldr(false, Reg::X8, Reg::X6, offsets::VIEW_BYTES);
            asm.ldr(false, Reg::X9, Reg::X6, offsets::VIEW_WIDTH);
            asm.ldr(false, Reg::X10, Reg::X6, offsets::VIEW_HEIGHT);
            asm.ldr(false, Reg::X11, Reg::X6, offsets::VIEW_DEPTH);
            asm.ldr(false, Reg::X12, Reg::X6, offsets::VIEW_COUNT);

            asm.str(true, Reg::X7, Reg::SP, v.words_off);
            asm.str(false, Reg::X8, Reg::SP, v.element_off);
            asm.str(false, Reg::X9, Reg::SP, v.width_off);
            asm.str(false, Reg::X10, Reg::SP, v.height_off);
            asm.str(false, Reg::X12, Reg::SP, v.count_off);

            asm.sub_imm(false, Reg::X13, Reg::X9, 1);
            asm.sub_imm(false, Reg::X14, Reg::X10, 1);
            asm.sub_imm(false, Reg::X15, Reg::X11, 1);
            asm.str(false, Reg::X13, Reg::SP, v.last_x_off);
            asm.str(false, Reg::X14, Reg::SP, v.last_y_off);
            asm.str(false, Reg::X15, Reg::SP, v.last_z_off);
            asm.str(false, Reg::XZR, Reg::SP, v.row_off);
            asm.str(false, Reg::XZR, Reg::SP, v.stencil_excl_off);
        }
    }

    let _ = pure_fns;
    let mut const_table_labels: HashMap<u32, (Label, usize, u32, u32)> = HashMap::new();
    let mut const_array_labels: HashMap<u32, Label> = HashMap::new();
    for (&arr_id, words) in &meta.const_arrays {
        let lbl = asm.label();
        rodata_tables.push((lbl, words.clone()));
        const_array_labels.insert(arr_id, lbl);
    }
    let mut q_lit_map: HashMap<u32, Label> = HashMap::new();
    let mut q_lits: Vec<(Label, u32)> = Vec::new();

    let mut sfx = Sfx {
        module,
        safety,
        global_safe_arith: &meta.global_safe_arith,
        global_safe_div: &meta.global_safe_div,
        stencil_2d: &meta.stencil_2d,
        asm,
        first_q_lit_pos: None,
        q_lit_map: &mut q_lit_map,
        q_lits: &mut q_lits,
        types: &meta.types,
        uniform: &meta.uniform,
        mask_bools: &meta.mask_bools,
        vlocs: &plan.vlocs,
        aliased: &plan.aliased,
        ext_live_regs: &plan.ext_live_regs,
        ext_save_off,
        const_tables: &mut meta.const_tables,
        const_table_labels: &mut const_table_labels,
        const_array_labels: &const_array_labels,
        rodata_tables,
        views: &views,
        loop_slots: &loop_slots,
        loop_active: &plan.loop_active,
        loop_idx_vec: &plan.loop_idx_vec,
        loop_limit: &plan.loop_limit,
        loop_ran: &plan.loop_ran,
        if_coalesce: &plan.if_coalesce,
        loop_idx_gprs,
        loops: Vec::new(),
        vfn_labels,
        arg_lane_offsets: &arg_lane_offsets,
        is_entry,
        predicated: !is_entry,
        cur_active: VLoc::Stack(if is_entry {
            all_ones_off
        } else {
            init_active_off
        }),
        call_active_off,
        mask_stack_base,
        mask_depth: 0,
        any_trap,
        counts_work,
        budget,
        bail_lbl,
        math_a_off,
        math_b_off,
        ramp_vec_off,
        all_ones_off,
        trap_vec_off,
        work_vec_off,
        linear_2d_off,
        linear_tmp_off,
        linear_save_x_off,
        linear_save_y_off,
        linear_save_z_off,
        call_arg_off,
        call_ret_off,
        loop_stage_off,
        subscript_slot_off,
        x_vec_off,
        y_vec_off,
        z_vec_off,
        coord_x_off,
        coord_y_off,
        coord_z_off,
    };

    if is_entry {
        // Emit row-invariant LICM preamble ONCE per scanline before `loop_hdr`!
        if let Some(ri) = row_inv {
            for inst in &func.body {
                if !ri.hoisted.contains(&inst.id.0) {
                    continue;
                }
                if let Some(&(axis, is_int)) = ri.coord_yz.get(&inst.id.0) {
                    let src_off = match (axis, is_int) {
                        (1, true) => y_vec_off,
                        (1, false) => coord_y_off,
                        (2, true) => z_vec_off,
                        _ => coord_z_off,
                    };
                    let d0 = plan.vlocs[inst.id.0 as usize][0];
                    let vd = Sfx::dst_v(d0, VReg::V28);
                    sfx.asm.ldr_q(vd, Reg::SP, src_off);
                    sfx.commit_v(d0, vd);
                } else {
                    sfx.emit_inst(inst);
                }
            }
        }

        sfx.asm.bind(loop_hdr);
        sfx.asm.ldr_q(VReg::V28, Reg::SP, x_vec_off);
        sfx.asm.vucvtf_4s(VReg::V28, VReg::V28);
        sfx.asm.str_q(VReg::V28, Reg::SP, coord_x_off);
        if any_trap {
            sfx.asm.vdup_4s_w(VReg::V27, Reg::XZR);
        }
        if counts_work {
            sfx.asm.vdup_4s_w(VReg::V28, Reg::XZR);
            sfx.asm.str_q(VReg::V28, Reg::SP, work_vec_off);
        }

        for inst in &func.body {
            if row_inv.is_some_and(|ri| ri.hoisted.contains(&inst.id.0)) {
                continue;
            }
            sfx.emit_inst(inst);
        }
    } else {
        sfx.emit_block(&func.body);
    }

    if is_entry {
        // 1. Check speculative integer/helper trap register `V27` BEFORE committing `ctx.left` or output!
        if any_trap {
            sfx.asm.vumaxv_4s(VReg::V29, VReg::V27);
            sfx.asm.fmov_s_to_w(Reg::X0, VReg::V29);
            sfx.asm.cbnz(false, Reg::X0, bail_lbl);
        }

        // 2. Check final quad work < threshold & accumulate into `ctx.left`.
        if counts_work {
            let threshold = entelechy_ir::WORK_BLOCK.min(budget.wrapping_add(1));
            sfx.asm.ldr_q(VReg::V28, Reg::SP, work_vec_off);
            sfx.asm.vumaxv_4s(VReg::V29, VReg::V28);
            sfx.asm.fmov_s_to_w(Reg::X0, VReg::V29);
            sfx.asm.mov_imm32(Reg::X1, threshold);
            sfx.asm.cmp(false, Reg::X0, Reg::X1);
            sfx.asm.b_cond(Cond::Hs, bail_lbl);

            sfx.asm.vumov_w_s(Reg::X0, VReg::V28, 0);
            sfx.asm.vumov_w_s(Reg::X1, VReg::V28, 1);
            sfx.asm.add(false, Reg::X0, Reg::X0, Reg::X1);
            sfx.asm.vumov_w_s(Reg::X1, VReg::V28, 2);
            sfx.asm.add(false, Reg::X0, Reg::X0, Reg::X1);
            sfx.asm.vumov_w_s(Reg::X1, VReg::V28, 3);
            sfx.asm.add(false, Reg::X0, Reg::X0, Reg::X1);
            sfx.asm.uxtw(Reg::X0, Reg::X0);
            sfx.asm.ldr(true, Reg::X1, Reg::X19, offsets::LEFT);
            sfx.asm.add(true, Reg::X1, Reg::X1, Reg::X0);
            sfx.asm.str(true, Reg::X1, Reg::X19, offsets::LEFT);
        }

        // 3. Store de-interleaved 4-wide results via hardware `ST1..ST4`.
        let mut out_locs: Vec<VLoc> = Vec::new();
        for res in &func.results {
            out_locs.extend_from_slice(&plan.vlocs[res.0 as usize]);
        }
        let out_words = out_locs.len();
        match out_words {
            0 => {}
            1 => {
                let v0 = sfx.read_v(out_locs[0], VReg::V28);
                sfx.asm.st1_4s(v0, Reg::X22);
            }
            2 => {
                sfx.load_v(VReg::V28, out_locs[0]);
                sfx.load_v(VReg::V29, out_locs[1]);
                sfx.asm.st2_4s(VReg::V28, Reg::X22);
            }
            3 => {
                sfx.load_v(VReg::V28, out_locs[0]);
                sfx.load_v(VReg::V29, out_locs[1]);
                sfx.load_v(VReg::V30, out_locs[2]);
                sfx.asm.st3_4s(VReg::V28, Reg::X22);
            }
            4 => {
                sfx.load_v(VReg::V28, out_locs[0]);
                sfx.load_v(VReg::V29, out_locs[1]);
                sfx.load_v(VReg::V30, out_locs[2]);
                sfx.load_v(VReg::V31, out_locs[3]);
                sfx.asm.st4_4s(VReg::V28, Reg::X22);
            }
            _ => {
                let elem_stride = (out_words * 4) as i32;
                for (k, &loc) in out_locs.iter().enumerate() {
                    let vk = sfx.read_v(loc, VReg::V28);
                    for lane_i in 0..4u32 {
                        sfx.asm.vumov_w_s(Reg::X0, vk, lane_i);
                        sfx.asm.str(
                            false,
                            Reg::X0,
                            Reg::X22,
                            (lane_i as i32) * elem_stride + (k * 4) as i32,
                        );
                    }
                }
            }
        }

        if out_words > 0 {
            sfx.asm
                .add_signed_imm(true, Reg::X22, Reg::X22, (out_words * 16) as i64, Reg::X16);
        }
        sfx.asm.add_imm(false, Reg::X23, Reg::X23, 4);
        sfx.asm.ldr_q(VReg::V28, Reg::SP, x_vec_off);
        sfx.splat_u32(VReg::V29, 4);
        sfx.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
        sfx.asm.str_q(VReg::V28, Reg::SP, x_vec_off);
        sfx.asm.sub_imm(false, Reg::X24, Reg::X24, 1);
        sfx.asm.cbnz(false, Reg::X24, loop_hdr);

        asm.bind(bail_lbl);
        asm.sub(false, Reg::X0, Reg::X25, Reg::X24);
        asm.lsl_imm(false, Reg::X0, Reg::X0, 2);
    } else {
        // Helper epilogue: store results into `[X24 + k * 16]`, propagate trap & work.
        let mut out_off = 0i32;
        for res in &func.results {
            for &loc in &plan.vlocs[res.0 as usize] {
                let vr = sfx.read_v(loc, VReg::V28);
                sfx.asm.str_q(vr, Reg::X24, out_off);
                out_off += 16;
            }
        }
        if any_trap {
            sfx.asm.ldr_q(VReg::V29, Reg::X25, 0);
            sfx.asm.vorr_16b(VReg::V29, VReg::V29, VReg::V27);
            sfx.asm.str_q(VReg::V29, Reg::X25, 0);
        }
        if counts_work {
            sfx.asm.ldr_q(VReg::V28, Reg::SP, work_vec_off);
            sfx.asm.str_q(VReg::V28, Reg::X26, 0);
        }
    }

    // Shared epilogue.
    let mut off = save_base as i32;
    for pair in saved_gprs.chunks(2) {
        if off <= 504 && pair.len() == 2 {
            asm.ldp_x(pair[0], pair[1], Reg::SP, off);
        } else {
            asm.ldr(true, pair[0], Reg::SP, off);
            if pair.len() == 2 {
                asm.ldr(true, pair[1], Reg::SP, off + 8);
            }
        }
        off += 16;
    }
    if is_entry {
        for pair in plan.used_d_callee.chunks(2) {
            if off <= 504 && pair.len() == 2 {
                asm.ldp_d(pair[0], pair[1], Reg::SP, off);
            } else {
                asm.ldr_fp(true, pair[0], Reg::SP, off);
                if pair.len() == 2 {
                    asm.ldr_fp(true, pair[1], Reg::SP, off + 8);
                }
            }
            off += 16;
        }
    } else {
        asm.restore_q_regs(&plan.used_q_callee, Reg::SP, off);
    }
    if fp_lr_off <= 504 {
        asm.ldp_x(Reg::FP, Reg::LR, Reg::SP, fp_lr_off as i32);
    } else {
        asm.add_signed_imm(true, Reg::X17, Reg::SP, i64::from(fp_lr_off), Reg::X16);
        asm.ldp_x(Reg::FP, Reg::LR, Reg::X17, 0);
    }
    asm.add_signed_imm(true, Reg::SP, Reg::SP, i64::from(frame_size), Reg::X16);
    asm.ret();

    // Emit 16-byte-aligned per-function 128-bit NEON literal pool immediately after
    // epilogue so PC-relative `LDR Qt, lit` stays well inside ±1 MiB range.
    if !q_lits.is_empty() {
        asm.align(16);
        for (lbl, bits) in q_lits {
            asm.bind(lbl);
            asm.emit_u32(bits);
            asm.emit_u32(bits);
            asm.emit_u32(bits);
            asm.emit_u32(bits);
        }
    }
}

struct Sfx<'a> {
    module: &'a Module,
    safety: &'a entelechy_ir::proof::FunctionSafety,
    global_safe_arith: &'a HashSet<u32>,
    global_safe_div: &'a HashSet<u32>,
    stencil_2d: &'a HashMap<u32, (i32, i32)>,
    asm: &'a mut Asm,
    first_q_lit_pos: Option<usize>,
    q_lit_map: &'a mut HashMap<u32, Label>,
    q_lits: &'a mut Vec<(Label, u32)>,
    types: &'a [Type],
    uniform: &'a [bool],
    mask_bools: &'a [bool],
    vlocs: &'a [Vec<VLoc>],
    aliased: &'a [bool],
    ext_live_regs: &'a HashMap<u32, Vec<VReg>>,
    ext_save_off: i32,
    const_tables: &'a mut HashMap<u32, ConstMatchTable>,
    const_table_labels: &'a mut HashMap<u32, (Label, usize, u32, u32)>,
    const_array_labels: &'a HashMap<u32, Label>,
    rodata_tables: &'a mut Vec<(Label, Vec<u32>)>,
    views: &'a [Option<SimdView>],
    loop_slots: &'a HashMap<u32, SimdLoopSlots>,
    loop_active: &'a HashMap<u32, VLoc>,
    loop_idx_vec: &'a HashMap<u32, VLoc>,
    loop_limit: &'a HashMap<u32, VLoc>,
    loop_ran: &'a HashMap<u32, VLoc>,
    if_coalesce: &'a HashMap<u32, CoalesceKind>,
    loop_idx_gprs: &'static [Reg],
    loops: Vec<(Vec<VLoc>, VLoc)>,
    vfn_labels: &'a [Label],
    arg_lane_offsets: &'a [i32],
    is_entry: bool,
    predicated: bool,
    cur_active: VLoc,
    call_active_off: i32,
    mask_stack_base: i32,
    mask_depth: usize,
    any_trap: bool,
    counts_work: bool,
    budget: u32,
    bail_lbl: Label,
    math_a_off: i32,
    math_b_off: i32,
    ramp_vec_off: i32,
    all_ones_off: i32,
    trap_vec_off: i32,
    work_vec_off: i32,
    linear_2d_off: i32,
    linear_tmp_off: i32,
    linear_save_x_off: i32,
    linear_save_y_off: i32,
    linear_save_z_off: i32,
    call_arg_off: i32,
    call_ret_off: i32,
    loop_stage_off: i32,
    subscript_slot_off: i32,
    x_vec_off: i32,
    y_vec_off: i32,
    z_vec_off: i32,
    coord_x_off: i32,
    coord_y_off: i32,
    coord_z_off: i32,
}

impl Sfx<'_> {
    #[inline]
    fn mask_slot(&self, depth: usize, which: usize) -> i32 {
        self.mask_stack_base + (depth as i32) * 48 + (which as i32) * 16
    }

    #[inline]
    fn read_v(&mut self, loc: VLoc, tmp: VReg) -> VReg {
        match loc {
            VLoc::Reg(r) => r,
            VLoc::Stack(off) => {
                self.asm.ldr_q(tmp, Reg::SP, off);
                tmp
            }
            VLoc::Const32(bits) => {
                self.splat_u32(tmp, bits);
                tmp
            }
        }
    }

    #[inline]
    fn dst_v(loc: VLoc, tmp: VReg) -> VReg {
        match loc {
            VLoc::Reg(r) => r,
            _ => tmp,
        }
    }

    #[inline]
    fn commit_v(&mut self, loc: VLoc, reg: VReg) {
        match loc {
            VLoc::Reg(r) if r == reg => {}
            VLoc::Reg(r) => self.asm.vmov_16b(r, reg),
            VLoc::Stack(off) => self.asm.str_q(reg, Reg::SP, off),
            VLoc::Const32(_) => unreachable!("cannot commit to Const32"),
        }
    }

    #[inline]
    fn load_v(&mut self, dst: VReg, loc: VLoc) {
        match loc {
            VLoc::Reg(r) => self.asm.vmov_16b(dst, r),
            VLoc::Stack(off) => self.asm.ldr_q(dst, Reg::SP, off),
            VLoc::Const32(bits) => self.splat_u32(dst, bits),
        }
    }

    /// Materializes a uniform 4-wide 32-bit constant into `dst` with ZERO
    /// GP->NEON cross-domain stalls:
    /// 1. 1-cycle `MOVI.4S` / `MVNI.4S` / `MOVI.4S MSL` for byte-shifted / inverted patterns;
    /// 2. 1-cycle `FMOV.4S #imm8` for common IEEE-754 floats (`±0.125..±31.0`);
    /// 3. 1-instruction PC-relative `LDR Qt, [PC, #lit]` from per-function 16B literal pool!
    fn splat_u32(&mut self, dst: VReg, bits: u32) {
        // 1. `MOVI.4S #imm8, LSL #{0,8,16,24}` (includes 0x0, 1..255, 0x8000_0000, etc.)
        if bits == 0 {
            self.asm.vmovi_4s(dst, 0, 0);
            return;
        }
        if (bits & 0xFFFF_FF00) == 0 {
            self.asm.vmovi_4s(dst, bits, 0);
            return;
        }
        if (bits & 0xFFFF_00FF) == 0 {
            self.asm.vmovi_4s(dst, (bits >> 8) & 0xFF, 1);
            return;
        }
        if (bits & 0xFF00_FFFF) == 0 {
            self.asm.vmovi_4s(dst, (bits >> 16) & 0xFF, 2);
            return;
        }
        if (bits & 0x00FF_FFFF) == 0 {
            self.asm.vmovi_4s(dst, (bits >> 24) & 0xFF, 3);
            return;
        }
        // 2. `MVNI.4S #imm8, LSL #{0,8,16,24}` (includes `0xFFFF_FFFF`, `-256..-1`, etc.)
        let inv = !bits;
        if inv == 0 {
            self.asm.vmvni_4s(dst, 0, 0);
            return;
        }
        if (inv & 0xFFFF_FF00) == 0 {
            self.asm.vmvni_4s(dst, inv, 0);
            return;
        }
        if (inv & 0xFFFF_00FF) == 0 {
            self.asm.vmvni_4s(dst, (inv >> 8) & 0xFF, 1);
            return;
        }
        if (inv & 0xFF00_FFFF) == 0 {
            self.asm.vmvni_4s(dst, (inv >> 16) & 0xFF, 2);
            return;
        }
        if (inv & 0x00FF_FFFF) == 0 {
            self.asm.vmvni_4s(dst, (inv >> 24) & 0xFF, 3);
            return;
        }
        // 3. `MOVI.4S #imm8, MSL #{8,16}` (includes `0xFFFF`, `0x00FF_FFFF`, etc.)
        if (bits & 0xFFFF_00FF) == 0x0000_00FF {
            self.asm.vmovi_4s_msl(dst, (bits >> 8) & 0xFF, false);
            return;
        }
        if (bits & 0xFF00_FFFF) == 0x0000_FFFF {
            self.asm.vmovi_4s_msl(dst, (bits >> 16) & 0xFF, true);
            return;
        }
        // 4. `FMOV.4S #imm8` (1-cycle float splat for ±0.125..±31.0!)
        if let Some(imm8) = Asm::encode_fmov_imm8(bits) {
            self.asm.vfmov_4s_imm8(dst, imm8);
            return;
        }
        // 5. PC-relative `LDR Qt, [PC, #lit]` from per-function deduplicated literal pool
        //    (flushed automatically by `maybe_flush_q_lits` well inside ARM64's ±1 MiB window).
        if self.first_q_lit_pos.is_none() {
            self.first_q_lit_pos = Some(self.asm.pos());
        }
        let lbl = *self.q_lit_map.entry(bits).or_insert_with(|| {
            let l = self.asm.label();
            self.q_lits.push((l, bits));
            l
        });
        self.asm.ldr_q_lit(dst, lbl);
    }

    /// Emits and resets pending 128-bit NEON literals behind an unconditional
    /// skip branch whenever the earliest pending `LDR Qt, lit` reaches half of
    /// ARM64's ±1 MiB `Branch19` PC-relative window.
    fn maybe_flush_q_lits(&mut self) {
        let Some(first) = self.first_q_lit_pos else {
            return;
        };
        let span = self
            .asm
            .pos()
            .saturating_sub(first)
            .saturating_add(self.q_lits.len() * 16);
        if span < 512 * 1024 {
            return;
        }
        let skip = self.asm.label();
        self.asm.b(skip);
        self.asm.align(16);
        for (lbl, bits) in self.q_lits.drain(..) {
            self.asm.bind(lbl);
            self.asm.emit_u32(bits);
            self.asm.emit_u32(bits);
            self.asm.emit_u32(bits);
            self.asm.emit_u32(bits);
        }
        self.q_lit_map.clear();
        self.first_q_lit_pos = None;
        self.asm.bind(skip);
    }

    /// ORs active fault bits from `ovf_reg` (`0xFFFF_FFFF` in faulting lanes)
    /// into pinned trap register `V27`. Clobbers `V29` and `ovf_reg`.
    fn record_trap_mask(&mut self, ovf_reg: VReg) {
        debug_assert!(self.any_trap);
        if self.predicated {
            let va = self.read_v(self.cur_active, VReg::V29);
            self.asm.vand_16b(ovf_reg, ovf_reg, va);
        }
        self.asm.vorr_16b(VReg::V27, VReg::V27, ovf_reg);
    }

    /// Saves all live allocated `VReg`s for `inst_id` (plus pinned `V27` when `any_trap`).
    fn save_ext_regs(&mut self, inst_id: u32) {
        if let Some(regs) = self.ext_live_regs.get(&inst_id) {
            self.asm.save_q_regs(regs, Reg::SP, self.ext_save_off);
        }
        if self.any_trap {
            self.asm.str_q(VReg::V27, Reg::SP, self.trap_vec_off);
        }
    }

    /// Restores all live allocated `VReg`s for `inst_id` (plus pinned `V27` when `any_trap`).
    fn restore_ext_regs(&mut self, inst_id: u32) {
        if let Some(regs) = self.ext_live_regs.get(&inst_id) {
            self.asm.restore_q_regs(regs, Reg::SP, self.ext_save_off);
        }
        if self.any_trap {
            self.asm.ldr_q(VReg::V27, Reg::SP, self.trap_vec_off);
        }
    }

    /// Invokes a C-ABI helper (using only `X` argument registers) while preserving
    /// every live vector register at `inst_id` and pinned `V27` when `any_trap`.
    fn call_ext(&mut self, inst_id: u32, addr: usize) {
        self.save_ext_regs(inst_id);
        self.asm.call_abs(addr);
        self.restore_ext_regs(inst_id);
    }

    /// Cycle-safe parallel copy of vector locations (`dst[k] <- src[k]`).
    fn copy_vlocs_parallel(&mut self, dst: &[VLoc], src: &[VLoc]) {
        let mut pending: Vec<(VLoc, VLoc)> = dst
            .iter()
            .zip(src)
            .filter_map(|(&d, &s)| (d != s).then_some((d, s)))
            .collect();
        while !pending.is_empty() {
            if let Some(pos) = pending
                .iter()
                .position(|&(d, _)| pending.iter().all(|&(_, s)| s != d))
            {
                let (d, s) = pending.swap_remove(pos);
                let vr = self.read_v(s, VReg::V28);
                self.commit_v(d, vr);
            } else {
                // Break a permutation cycle via `math_a_off`.
                let (_, s0) = pending[0];
                let vr = self.read_v(s0, VReg::V28);
                self.asm.str_q(vr, Reg::SP, self.math_a_off);
                let temp = VLoc::Stack(self.math_a_off);
                for pair in &mut pending {
                    if pair.1 == s0 {
                        pair.1 = temp;
                    }
                }
            }
        }
    }

    fn zip2(
        &mut self,
        wa: &[VLoc],
        wb: &[VLoc],
        dst: &[VLoc],
        mut f: impl FnMut(&mut Self, VReg, VReg, VReg),
    ) {
        for (k, &d) in dst.iter().enumerate() {
            let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
            let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
            let va = self.read_v(sa, VReg::V28);
            let vb = self.read_v(sb, VReg::V29);
            let vd = Self::dst_v(d, VReg::V28);
            f(self, vd, va, vb);
            self.commit_v(d, vd);
        }
    }

    fn zip3(
        &mut self,
        wa: &[VLoc],
        wb: &[VLoc],
        wc: &[VLoc],
        dst: &[VLoc],
        mut f: impl FnMut(&mut Self, VReg, VReg, VReg, VReg),
    ) {
        for (k, &d) in dst.iter().enumerate() {
            let sa = if wa.len() == 1 { wa[0] } else { wa[k] };
            let sb = if wb.len() == 1 { wb[0] } else { wb[k] };
            let sc = if wc.len() == 1 { wc[0] } else { wc[k] };
            let va = self.read_v(sa, VReg::V28);
            let vb = self.read_v(sb, VReg::V29);
            let vc = self.read_v(sc, VReg::V30);
            let vd = Self::dst_v(d, VReg::V28);
            f(self, vd, va, vb, vc);
            self.commit_v(d, vd);
        }
    }

    fn emit_block(&mut self, body: &[Instruction]) {
        for inst in body {
            self.emit_inst(inst);
        }
    }

    fn emit_inst(&mut self, inst: &Instruction) {
        let id = inst.id.0 as usize;
        if self.aliased[id] {
            return;
        }
        self.maybe_flush_q_lits();
        let ty = inst.ty;
        let dst = self.vlocs[id].clone();

        match &inst.op {
            Op::Const(value) => {
                if dst.iter().all(|l| matches!(l, VLoc::Const32(_))) {
                    return;
                }
                for (&loc, word) in dst.iter().zip(value.words()) {
                    let vd = Self::dst_v(loc, VReg::V28);
                    self.splat_u32(vd, word);
                    self.commit_v(loc, vd);
                }
            }
            Op::Param(index) => {
                let mut byte_off = 0i32;
                for p in &self.module.manifest.params[..*index as usize] {
                    byte_off += (entelechy_ir::words(&self.module.structs, p.ty) * 4) as i32;
                }
                for (k, &loc) in dst.iter().enumerate() {
                    self.asm
                        .ldr(false, Reg::X0, Reg::X21, byte_off + (k as i32) * 4);
                    let vd = Self::dst_v(loc, VReg::V28);
                    self.asm.vdup_4s_w(vd, Reg::X0);
                    self.commit_v(loc, vd);
                }
            }
            Op::Arg(index) => {
                debug_assert!(!self.is_entry);
                let base = self.arg_lane_offsets[*index as usize];
                for (k, &loc) in dst.iter().enumerate() {
                    let vd = Self::dst_v(loc, VReg::V28);
                    self.asm.ldr_q(vd, Reg::X23, base + (k as i32) * 16);
                    self.commit_v(loc, vd);
                }
            }
            Op::Coord => {
                let d0 = Self::dst_v(dst[0], VReg::V28);
                self.asm.ldr_q(d0, Reg::SP, self.coord_x_off);
                self.commit_v(dst[0], d0);
                let d1 = Self::dst_v(dst[1], VReg::V28);
                self.asm.ldr_q(d1, Reg::SP, self.coord_y_off);
                self.commit_v(dst[1], d1);
                if ty == Type::Vec3 {
                    let d2 = Self::dst_v(dst[2], VReg::V28);
                    self.asm.ldr_q(d2, Reg::SP, self.coord_z_off);
                    self.commit_v(dst[2], d2);
                }
            }
            Op::Element => {
                self.asm.ldr_q(VReg::V28, Reg::SP, self.z_vec_off);
                self.asm.ldr(false, Reg::X0, Reg::X19, offsets::HEIGHT);
                self.asm.vdup_4s_w(VReg::V29, Reg::X0);
                self.asm.vmul_4s(VReg::V28, VReg::V28, VReg::V29);
                self.asm.ldr_q(VReg::V29, Reg::SP, self.y_vec_off);
                self.asm.vadd_4s(VReg::V28, VReg::V28, VReg::V29);
                self.asm.ldr(false, Reg::X0, Reg::X19, offsets::WIDTH);
                self.asm.vdup_4s_w(VReg::V29, Reg::X0);
                self.asm.vmul_4s(VReg::V28, VReg::V28, VReg::V29);
                self.asm.ldr_q(VReg::V29, Reg::SP, self.x_vec_off);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vadd_4s(vd, VReg::V28, VReg::V29);
                self.commit_v(dst[0], vd);
            }
            Op::Domain => {
                self.asm.ldr(false, Reg::X0, Reg::X19, offsets::WIDTH);
                let d0 = Self::dst_v(dst[0], VReg::V28);
                self.asm.vdup_4s_w(d0, Reg::X0);
                if ty == Type::Int {
                    self.commit_v(dst[0], d0);
                } else {
                    self.asm.vucvtf_4s(d0, d0);
                    self.commit_v(dst[0], d0);
                    self.asm.ldr(false, Reg::X0, Reg::X19, offsets::HEIGHT);
                    let d1 = Self::dst_v(dst[1], VReg::V28);
                    self.asm.vdup_4s_w(d1, Reg::X0);
                    self.asm.vucvtf_4s(d1, d1);
                    self.commit_v(dst[1], d1);
                    if ty == Type::Vec3 {
                        self.asm.ldr(false, Reg::X0, Reg::X19, offsets::DEPTH);
                        let d2 = Self::dst_v(dst[2], VReg::V28);
                        self.asm.vdup_4s_w(d2, Reg::X0);
                        self.asm.vucvtf_4s(d2, d2);
                        self.commit_v(dst[2], d2);
                    }
                }
            }
            Op::Time => self.splat_ctx_u32(offsets::TIME, dst[0]),
            Op::Rate => self.splat_ctx_u32(offsets::RATE, dst[0]),
            Op::Queued => self.splat_ctx_u32(offsets::QUEUED, dst[0]),
            Op::Pads => self.splat_ctx_u32(offsets::PADS, dst[0]),
            Op::Scale => self.splat_ctx_u32(offsets::SCALE, dst[0]),
            Op::Pointer => {
                self.splat_ctx_u32(offsets::POINTER, dst[0]);
                self.splat_ctx_u32(offsets::POINTER + 4, dst[1]);
            }
            Op::Wheel => {
                self.splat_ctx_u32(offsets::WHEEL, dst[0]);
                self.splat_ctx_u32(offsets::WHEEL + 4, dst[1]);
            }
            Op::Window => {
                self.splat_ctx_u32(offsets::WINDOW, dst[0]);
                self.splat_ctx_u32(offsets::WINDOW + 4, dst[1]);
            }
            Op::PointerDown => {
                self.asm.mov(true, Reg::X0, Reg::X19);
                self.asm.mov_imm32(Reg::X1, 0);
                self.call_ext(inst.id.0, crate::entelechy_jit_button as *const () as usize);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vdup_4s_w(vd, Reg::X0);
                self.commit_v(dst[0], vd);
            }
            Op::Key(code) | Op::Button(code) | Op::Typed(code) => {
                let addr = match inst.op {
                    Op::Key(_) => crate::entelechy_jit_key as *const () as usize,
                    Op::Button(_) => crate::entelechy_jit_button as *const () as usize,
                    _ => crate::entelechy_jit_typed as *const () as usize,
                };
                let c_loc = self.vlocs[code.0 as usize][0];
                if self.uniform[code.0 as usize] {
                    match c_loc {
                        VLoc::Const32(bits) => self.asm.mov_imm32(Reg::X1, bits),
                        _ => {
                            let vc = self.read_v(c_loc, VReg::V28);
                            self.asm.vumov_w_s(Reg::X1, vc, 0);
                        }
                    }
                    self.asm.mov(true, Reg::X0, Reg::X19);
                    self.call_ext(inst.id.0, addr);
                    let vd = Self::dst_v(dst[0], VReg::V28);
                    self.asm.vdup_4s_w(vd, Reg::X0);
                    self.commit_v(dst[0], vd);
                } else {
                    let vc = self.read_v(c_loc, VReg::V28);
                    self.asm.str_q(vc, Reg::SP, self.math_a_off);
                    for lane_i in 0..4i32 {
                        self.asm
                            .ldr(false, Reg::X1, Reg::SP, self.math_a_off + lane_i * 4);
                        self.asm.mov(true, Reg::X0, Reg::X19);
                        self.call_ext(inst.id.0, addr);
                        self.asm
                            .str(false, Reg::X0, Reg::SP, self.math_b_off + lane_i * 4);
                    }
                    let vd = Self::dst_v(dst[0], VReg::V28);
                    self.asm.ldr_q(vd, Reg::SP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                }
            }
            Op::Stick(which) => {
                let w_loc = self.vlocs[which.0 as usize][0];
                if self.uniform[which.0 as usize] {
                    match w_loc {
                        VLoc::Const32(bits) => self.asm.mov_imm32(Reg::X0, bits),
                        _ => {
                            let vw = self.read_v(w_loc, VReg::V28);
                            self.asm.vumov_w_s(Reg::X0, vw, 0);
                        }
                    }
                    let oob = self.asm.label();
                    let done = self.asm.label();
                    self.asm.cmp_imm(false, Reg::X0, 3);
                    self.asm.b_cond(Cond::Hs, oob);
                    self.asm.uxtw(Reg::X0, Reg::X0);
                    self.asm.add_signed_imm(
                        true,
                        Reg::X1,
                        Reg::X19,
                        i64::from(offsets::STICKS),
                        Reg::X16,
                    );
                    self.asm.add_lsl(true, Reg::X1, Reg::X1, Reg::X0, 3);
                    self.asm.ldr(false, Reg::X2, Reg::X1, 0);
                    self.asm.ldr(false, Reg::X3, Reg::X1, 4);
                    self.asm.b(done);
                    self.asm.bind(oob);
                    self.asm.mov_imm32(Reg::X2, 0);
                    self.asm.mov_imm32(Reg::X3, 0);
                    self.asm.bind(done);
                    let d0 = Self::dst_v(dst[0], VReg::V28);
                    self.asm.vdup_4s_w(d0, Reg::X2);
                    self.commit_v(dst[0], d0);
                    let d1 = Self::dst_v(dst[1], VReg::V28);
                    self.asm.vdup_4s_w(d1, Reg::X3);
                    self.commit_v(dst[1], d1);
                } else {
                    let vw = self.read_v(w_loc, VReg::V28);
                    self.asm.vmov_16b(VReg::V30, vw);
                    self.asm.vdup_4s_w(VReg::V28, Reg::XZR);
                    self.asm.vdup_4s_w(VReg::V29, Reg::XZR);
                    self.asm.add_signed_imm(
                        true,
                        Reg::X4,
                        Reg::X19,
                        i64::from(offsets::STICKS),
                        Reg::X16,
                    );
                    for lane_i in 0..4u32 {
                        let skip = self.asm.label();
                        self.asm.vumov_w_s(Reg::X0, VReg::V30, lane_i);
                        self.asm.cmp_imm(false, Reg::X0, 3);
                        self.asm.b_cond(Cond::Hs, skip);
                        self.asm.uxtw(Reg::X0, Reg::X0);
                        self.asm.add_lsl(true, Reg::X1, Reg::X4, Reg::X0, 3);
                        self.asm.ldr(false, Reg::X2, Reg::X1, 0);
                        self.asm.ldr(false, Reg::X3, Reg::X1, 4);
                        self.asm.vins_s_w(VReg::V28, lane_i, Reg::X2);
                        self.asm.vins_s_w(VReg::V29, lane_i, Reg::X3);
                        self.asm.bind(skip);
                    }
                    self.commit_v(dst[0], VReg::V28);
                    self.commit_v(dst[1], VReg::V29);
                }
            }
            Op::Subscript(array, index) => self.emit_subscript(*array, *index, &dst),
            Op::Count(input) => {
                let v = self.views[*input as usize].expect("settled view");
                self.asm.ldr(false, Reg::X0, Reg::SP, v.count_off);
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.asm.vdup_4s_w(vd, Reg::X0);
                self.commit_v(dst[0], vd);
            }
            Op::Size(input) => {
                let v = self.views[*input as usize].expect("settled view");
                self.asm.ldr(false, Reg::X0, Reg::SP, v.width_off);
                let d0 = Self::dst_v(dst[0], VReg::V28);
                self.asm.vdup_4s_w(d0, Reg::X0);
                if ty == Type::Int {
                    self.commit_v(dst[0], d0);
                } else {
                    self.asm.vucvtf_4s(d0, d0);
                    self.commit_v(dst[0], d0);
                    self.asm.ldr(false, Reg::X0, Reg::SP, v.height_off);
                    let d1 = Self::dst_v(dst[1], VReg::V28);
                    self.asm.vdup_4s_w(d1, Reg::X0);
                    self.asm.vucvtf_4s(d1, d1);
                    self.commit_v(dst[1], d1);
                    if ty == Type::Vec3 {
                        self.asm.ldr(false, Reg::X0, Reg::SP, v.last_z_off);
                        self.asm.add_imm(false, Reg::X0, Reg::X0, 1);
                        let d2 = Self::dst_v(dst[2], VReg::V28);
                        self.asm.vdup_4s_w(d2, Reg::X0);
                        self.asm.vucvtf_4s(d2, d2);
                        self.commit_v(dst[2], d2);
                    }
                }
            }
            Op::Construct(parts) => {
                // Only converting float-vector constructors reach here (non-converting are aliased).
                for (k, part) in parts.iter().enumerate() {
                    let s = self.vlocs[part.0 as usize][0];
                    let vr = self.read_v(s, VReg::V28);
                    if matches!(self.types[part.0 as usize], Type::Int | Type::Bool) {
                        let vd = Self::dst_v(dst[k], VReg::V28);
                        self.asm.vscvtf_4s(vd, vr);
                        self.commit_v(dst[k], vd);
                    } else {
                        self.commit_v(dst[k], vr);
                    }
                }
            }
            Op::Extract(source, component) => {
                let src = self.vlocs[source.0 as usize].clone();
                let (start, n) = match self.types[source.0 as usize] {
                    Type::Struct(si) => (
                        field_offset(self.module, si, *component as usize),
                        dst.len(),
                    ),
                    other if other.order().is_some() => {
                        let n = usize::from(other.order().unwrap_or(1));
                        (*component as usize * n, n)
                    }
                    _ => (*component as usize, 1),
                };
                self.copy_vlocs_parallel(&dst, &src[start..start + n]);
            }
            Op::Unary(op, a) => {
                let wa = self.vlocs[a.0 as usize].clone();
                let a_ty = self.types[a.0 as usize];
                match op {
                    UnaryOp::Neg if a_ty.is_int_kind() => {
                        let safe = self.global_safe_arith.contains(&inst.id.0)
                            || (!self.predicated && self.safety.no_overflow_int.contains(&inst.id));
                        for (&d, &s) in dst.iter().zip(&wa) {
                            let va = self.read_v(s, VReg::V28);
                            if safe {
                                let vd = Self::dst_v(d, VReg::V28);
                                self.asm.vneg_4s(vd, va);
                                self.commit_v(d, vd);
                            } else {
                                self.asm.vneg_4s(VReg::V30, va);
                                self.splat_u32(VReg::V31, 0x8000_0000);
                                self.asm.vcmeq_4s(VReg::V31, va, VReg::V31);
                                self.record_trap_mask(VReg::V31);
                                self.commit_v(d, VReg::V30);
                            }
                        }
                    }
                    UnaryOp::Neg => {
                        for (&d, &s) in dst.iter().zip(&wa) {
                            let va = self.read_v(s, VReg::V28);
                            let vd = Self::dst_v(d, VReg::V28);
                            self.asm.vfneg_4s(vd, va);
                            self.commit_v(d, vd);
                        }
                    }
                    UnaryOp::Not => {
                        let va = self.read_v(wa[0], VReg::V28);
                        let vd = Self::dst_v(dst[0], VReg::V28);
                        if self.mask_bools[id] {
                            self.asm.vmvn_16b(vd, va);
                        } else {
                            self.splat_u32(VReg::V29, 0);
                            self.asm.vcmeq_4s(vd, va, VReg::V29);
                            self.asm.vushr_imm_4s(vd, vd, 31);
                        }
                        self.commit_v(dst[0], vd);
                    }
                }
            }
            Op::Binary(op, a, b) => self.emit_binary(inst.id, *op, *a, *b, &dst),
            Op::Intrinsic(intrinsic, args) => self.emit_intrinsic(inst.id, *intrinsic, args, &dst),
            Op::Call(callee, args) => self.emit_call(inst.id.0, *callee as usize, args, &dst),
            Op::Sample(input) => self.emit_sample(*input, &dst),
            Op::At(input, address) => self.emit_at(inst.id, *input, *address, &dst),
            Op::Part { input, at, path } => self.emit_part(inst.id, *input, *at, path, &dst),
            Op::AtLinear(input, position) => {
                self.emit_at_linear(inst.id.0, *input, *position, ty, &dst)
            }
            Op::Carried => {
                let carried = self.loops.last().expect("carried in loop").0.clone();
                self.copy_vlocs_parallel(&dst, &carried);
            }
            Op::Index => {
                let idx_loc = self.loops.last().expect("index in loop").1;
                let vi = self.read_v(idx_loc, VReg::V28);
                self.commit_v(dst[0], vi);
            }
            Op::Spend(loop_id) => {
                let ran_loc = self.loop_ran[&loop_id.0];
                self.load_v(VReg::V28, ran_loc);
                if self.counts_work {
                    if self.predicated {
                        let va = self.read_v(self.cur_active, VReg::V29);
                        self.asm.vand_16b(VReg::V28, VReg::V28, va);
                    }
                    self.asm.ldr_q(VReg::V29, Reg::SP, self.work_vec_off);
                    self.asm.vadd_4s(VReg::V29, VReg::V29, VReg::V28);
                    self.asm.str_q(VReg::V29, Reg::SP, self.work_vec_off);
                }
                self.commit_v(dst[0], VReg::V28);
            }
            Op::Look => {
                if self.counts_work {
                    let threshold = entelechy_ir::WORK_BLOCK.min(self.budget.wrapping_add(1));
                    self.asm.ldr_q(VReg::V28, Reg::SP, self.work_vec_off);
                    self.asm.vumaxv_4s(VReg::V29, VReg::V28);
                    self.asm.fmov_s_to_w(Reg::X0, VReg::V29);
                    self.asm.mov_imm32(Reg::X1, threshold);
                    self.asm.cmp(false, Reg::X0, Reg::X1);
                    if self.is_entry {
                        self.asm.b_cond(Cond::Hs, self.bail_lbl);
                    } else {
                        let ok = self.asm.label();
                        self.asm.b_cond(Cond::Lo, ok);
                        self.asm.ldr_q(VReg::V27, Reg::SP, self.all_ones_off);
                        self.asm.bind(ok);
                    }
                }
                let vd = Self::dst_v(dst[0], VReg::V28);
                self.splat_u32(vd, 0);
                self.commit_v(dst[0], vd);
            }
            Op::Loop {
                count,
                bound,
                init,
                until,
                body,
            } => self.emit_loop(id as u32, *count, *bound, *init, until.as_ref(), body, &dst),
            Op::If {
                condition,
                then,
                otherwise,
            } => self.emit_if(id as u32, *condition, then, otherwise, &dst),
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => self.emit_match(id as u32, *scrutinee, arms, otherwise, &dst),
            _ => unreachable!("checked eligible"),
        }
    }

    fn splat_ctx_u32(&mut self, offset: i32, dst: VLoc) {
        self.asm.ldr(false, Reg::X0, Reg::X19, offset);
        let vd = Self::dst_v(dst, VReg::V28);
        self.asm.vdup_4s_w(vd, Reg::X0);
        self.commit_v(dst, vd);
    }
}
