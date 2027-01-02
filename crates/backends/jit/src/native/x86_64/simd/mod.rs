//! First-party width-polymorphic x86-64 SPMD native compiler (`8-wide AVX2` / `4-wide SSE4.1/4.2`) for `Mode::Map`.
//!
//! Emits a `SimdEntry` (`fn(*mut Ctx, u32, u32, u32, u32, *mut u32) -> u32`)
//! and any called SIMD helper functions directly into the module's [`Asm`]
//! buffer (supporting both SysV AMD64 on macOS/Linux and Win64 ABI on Windows).
//! Dispatches at compile time via [`CpuFeatures::host().avx2`]:
//! - **AVX2 hosts**: 8 horizontally adjacent elements per iteration in 256-bit
//!   `YMM1..YMM13` with 3-operand VEX instructions, hardware 8-wide variable
//!   shifts (`VPSLLVD`/`VPSRLVD`/`VPSRAVD`), 256-bit `VFMADD213PS`, 4-byte
//!   RIP-relative `VBROADCASTSS`, `VPMOVZXBD`/`SXBD`/`ZXWD`/`SXWD` narrow loads,
//!   8-wide AoS<->SoA transposes, and clean `VZEROUPPER` ABI transitions;
//! - **SSE4.1/4.2 hosts**: 100% bit-identical 4-wide 128-bit `XMM1..XMM13`
//!   fallback.
//!
//! - Shared `native/analysis.rs` passes: Row-Invariant LICM scanline hoisting,
//!   path-insensitive global integer interval proofs (`collect_global_safe_ints`),
//!   lane-uniform propagation (uniform `If`/`Match`/`Loop`/1D `At`/LUT), and
//!   `SignedDivMagic` 4-wide constant division/remainder via SSE4.1 `PMULDQ`;
//! - Zero-copy SSA aliasing (`Op::Carried`, `Op::Extract`, non-converting
//!   `Op::Construct`) and multi-lane `VLoc::Const32` literals;
//! - 4×4 SSE matrix transpose for contiguous `Vec4` loads/stores (`LD1`/`LD2`/`LD4`
//!   & `ST1`/`ST2`/`ST4`) plus inline 2D bilinear `Op::AtLinear`;
//! - Speculative 4-lane integer fault tracking into pinned `XMM13` (`trap_vec`)
//!   with exact clean bailout to scalar replay on fault;
//! - Predicated `active_mask` control flow with `PTEST` coherent branch/arm
//!   skipping and SSE4.1 `BLENDVPS`, plus 4-wide helper functions & work budget.

mod arith;
mod control;
mod memory;
mod ops;
mod regalloc;

use std::collections::{HashMap, HashSet};

use entelechy_abi::Type;
use entelechy_ir::{Function, Instruction, Module, Op, UnaryOp, Validated};

use super::asm::{Asm, Cc, Label, Reg, X64Target, Xmm};
use crate::layout::{self, ConstMatchTable, field_offset, holds_wide};
use crate::native::analysis::{
    RowInvariantPlan, collect_called_fns, collect_const_fn_words, collect_row_invariant,
    find_divergent_wide_loop, pure_row_inv_functions,
};
use crate::native::simd_common::{
    CoalesceKind, FnMeta, SimdFnKind, SimdLoopSlots, SimdView, analyze_function,
};
use crate::offsets;
use regalloc::{CALLEE_XMMS_8, TRAP_XMM, VRegPlan, allocate_vregs};

/// Diagnostic summary of whether x86-64 SIMD (`AVX2 8-wide` or `SSE4.1 4-wide`) was emitted.
#[derive(Clone, Debug)]
pub(crate) struct NativeSimdOutcome {
    pub(crate) loss: Option<&'static str>,
    pub(crate) pass: &'static str,
    pub(crate) reason: String,
    #[allow(dead_code)]
    pub(crate) elided_checks_extra: Option<usize>,
}

impl NativeSimdOutcome {
    pub(crate) fn accepted(avx2: bool) -> Self {
        if avx2 {
            Self {
                loss: None,
                pass: "native.avx2_8wide",
                reason: "compiled 8-wide x86-64 AVX2 SPMD entry".to_owned(),
                elided_checks_extra: None,
            }
        } else {
            Self {
                loss: None,
                pass: "native.sse41_4wide",
                reason: "compiled 4-wide x86-64 SSE4.1 SPMD entry".to_owned(),
                elided_checks_extra: None,
            }
        }
    }

    pub(crate) fn not_map() -> Self {
        Self {
            loss: None,
            pass: "native.scalar",
            reason: "non-Map mode uses scalar native x86-64 code".to_owned(),
            elided_checks_extra: None,
        }
    }

    fn declined(avx2: bool, loss: &'static str, reason: impl Into<String>) -> Self {
        Self {
            loss: Some(loss),
            pass: if avx2 {
                "native.avx2_8wide"
            } else {
                "native.sse41_4wide"
            },
            reason: reason.into(),
            elided_checks_extra: None,
        }
    }
}

/// Where one SIMD vector lane (`8 x 32-bit` AVX2 YMM or `4 x 32-bit` SSE4.1 XMM) lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VLoc {
    /// Physical vector register (`YMM1..YMM13` in AVX2, `XMM1..XMM13` in SSE4.1).
    Reg(Xmm),
    /// RSP-relative stack slot (`[RSP + off]`, 32 B in AVX2 / 16 B in SSE4.1).
    Stack(i32),
    /// Compile-time uniform 32-bit scalar constant broadcast on demand.
    Const32(u32),
}

/// Attempts to emit an x86-64 `SimdEntry` (`8-wide AVX2` when supported by the
/// host CPU, falling back cleanly to `4-wide SSE4.1/4.2`) plus any called SIMD
/// helper functions for `module` into `asm`.
pub(crate) fn compile_simd_into(
    asm: &mut Asm,
    module: &Validated,
    safety: &entelechy_ir::proof::SafetyFacts,
    target: X64Target,
) -> (Option<usize>, NativeSimdOutcome) {
    let want_avx2 = target.features.avx2;
    let (entry, outcome) = compile_simd_with_mode(asm, module, safety, target, want_avx2);
    if entry.is_none() && want_avx2 && outcome.loss == Some("simd_frame_budget") {
        // If a large kernel exceeds the 256-bit frame budget, fall back to
        // 4-wide SSE4.1 rather than dropping all the way to scalar.
        return compile_simd_with_mode(asm, module, safety, target, false);
    }
    (entry, outcome)
}

fn compile_simd_with_mode(
    asm: &mut Asm,
    module: &Validated,
    safety: &entelechy_ir::proof::SafetyFacts,
    target: X64Target,
    avx2: bool,
) -> (Option<usize>, NativeSimdOutcome) {
    for port in module
        .manifest
        .inputs
        .iter()
        .chain(&module.manifest.outputs)
    {
        if holds_wide(module, port.element()) {
            return (
                None,
                NativeSimdOutcome::declined(avx2, "simd_wide_port", "64-bit port uses scalar path"),
            );
        }
    }
    for param in &module.manifest.params {
        if holds_wide(module, param.ty) {
            return (
                None,
                NativeSimdOutcome::declined(
                    avx2,
                    "simd_wide_param",
                    "64-bit param uses scalar path",
                ),
            );
        }
    }

    let mut called_fns = HashSet::new();
    collect_called_fns(module, &module.entry.body, &mut called_fns);

    for &idx in &called_fns {
        if let Some((count, words)) = find_divergent_wide_loop(module, &module.functions[idx].body)
        {
            return (
                None,
                NativeSimdOutcome::declined(
                    avx2,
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
                avx2,
                "simd_divergent_wide_loop",
                format!("divergent loop (count {count}, {words}-word carry) kept scalar"),
            ),
        );
    }

    let pure_fns = pure_row_inv_functions(module, safety);
    let const_fn_words = collect_const_fn_words(module);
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
                NativeSimdOutcome::declined(
                    avx2,
                    "simd_wide_helper",
                    "64-bit helper uses scalar path",
                ),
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
                NativeSimdOutcome::declined(
                    avx2,
                    "simd_wide_helper",
                    "helper exceeds SIMD arg budget",
                ),
            );
        }
        match analyze_function(module, func, &safety.functions[idx], &pure_fns, true) {
            Ok(meta) => {
                any_trap |= meta.has_trap;
                *slot = Some(meta);
            }
            Err((loss, why)) => return (None, NativeSimdOutcome::declined(avx2, loss, why)),
        }
    }

    let mut entry_meta =
        match analyze_function(module, &module.entry, &safety.entry, &pure_fns, false) {
            Ok(m) => m,
            Err((loss, why)) => return (None, NativeSimdOutcome::declined(avx2, loss, why)),
        };
    if module
        .entry
        .results
        .iter()
        .any(|r| holds_wide(module, entry_meta.types[r.0 as usize]))
    {
        return (
            None,
            NativeSimdOutcome::declined(
                avx2,
                "simd_wide_result",
                "64-bit entry result uses scalar path",
            ),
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

    let mut helper_plans: Vec<Option<VRegPlan>> =
        (0..module.functions.len()).map(|_| None).collect();
    let mut max_helper_frame = 0u32;
    let width_label = if avx2 { "8-wide AVX2" } else { "4-wide SSE4.1" };
    for idx in 0..module.functions.len() {
        let Some(meta) = &helper_metas[idx] else {
            continue;
        };
        let plan = allocate_vregs(
            target,
            module,
            &module.functions[idx],
            &meta.types,
            &meta.uniform,
            &meta.global_safe_arith,
            &const_fn_words,
            &meta.const_tables,
            None,
            any_trap,
            avx2,
        );
        let est = estimate_frame(
            target,
            meta,
            &plan,
            SimdFnKind::Helper(idx),
            any_trap,
            module.counts_work(),
            avx2,
        );
        if est > 64 * 1024 {
            return (
                None,
                NativeSimdOutcome::declined(
                    avx2,
                    "simd_frame_budget",
                    format!("{width_label} helper frame ({est} B) exceeded budget"),
                ),
            );
        }
        max_helper_frame = max_helper_frame.max(est);
        helper_plans[idx] = Some(plan);
    }

    let entry_plan = allocate_vregs(
        target,
        module,
        &module.entry,
        &entry_meta.types,
        &entry_meta.uniform,
        &entry_meta.global_safe_arith,
        &const_fn_words,
        &entry_meta.const_tables,
        Some(&entry_row_inv),
        any_trap,
        avx2,
    );
    let entry_est = estimate_frame(
        target,
        &entry_meta,
        &entry_plan,
        SimdFnKind::Entry,
        any_trap,
        module.counts_work(),
        avx2,
    );
    if (entry_est + max_helper_frame) as usize > crate::frame::MAX_FRAME_BYTES / 2 {
        return (
            None,
            NativeSimdOutcome::declined(
                avx2,
                "simd_frame_budget",
                format!("{width_label} frame ({entry_est} B) exceeded budget"),
            ),
        );
    }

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
            target,
            asm,
            module,
            &module.functions[idx],
            &safety.functions[idx],
            SimdFnKind::Helper(idx),
            &mut meta,
            &plan,
            None,
            any_trap,
            avx2,
            &vfn_labels,
            &mut rodata_tables,
        );
    }

    asm.align(16);
    let entry_off = asm.pos();
    emit_simd_function(
        target,
        asm,
        module,
        &module.entry,
        &safety.entry,
        SimdFnKind::Entry,
        &mut entry_meta,
        &entry_plan,
        Some(&entry_row_inv),
        any_trap,
        avx2,
        &vfn_labels,
        &mut rodata_tables,
    );

    for (lbl, words) in rodata_tables {
        asm.align_zero(8);
        asm.bind(lbl);
        for w in words {
            asm.emit_u32(w);
        }
    }

    (Some(entry_off), NativeSimdOutcome::accepted(avx2))
}

fn estimate_frame(
    target: X64Target,
    meta: &FnMeta,
    plan: &VRegPlan,
    kind: SimdFnKind,
    any_trap: bool,
    counts_work: bool,
    avx2: bool,
) -> u32 {
    let vb = if avx2 { 32u32 } else { 16u32 };
    let mut bytes = target.outgoing_arg_bytes() + ((plan.stack_bytes + 15) & !15);
    bytes += 19 * vb;
    bytes += (meta.max_cf_depth as u32) * (3 * vb);
    if meta.has_inline_linear_2d {
        bytes += 18 * vb;
    }
    if meta.max_fallback_linear_words > 0 {
        bytes += ((meta.max_fallback_linear_words as u32 * 4).max(16) + 15) & !15;
        bytes += 3 * vb;
    }
    bytes += (meta.max_call_arg_lanes as u32) * vb;
    bytes += (meta.max_call_ret_lanes as u32) * vb;
    bytes += (meta.max_loop_carried_lanes as u32) * vb;
    bytes += (meta.max_subscript_lanes as u32) * vb;
    bytes += (plan.max_ext_live as u32) * vb;
    bytes += (meta.loop_ids.len() as u32) * 48;
    bytes += (meta.read_inputs.len() as u32) * 48;
    if kind == SimdFnKind::Entry {
        bytes += 128;
    } else {
        bytes += 8 * vb;
    }
    if any_trap || counts_work {
        bytes += vb * 2;
    }
    bytes + 256
}

#[allow(clippy::too_many_arguments)]
fn emit_simd_function(
    target: X64Target,
    asm: &mut Asm,
    module: &Module,
    func: &Function,
    safety: &entelechy_ir::proof::FunctionSafety,
    kind: SimdFnKind,
    meta: &mut FnMeta,
    plan: &VRegPlan,
    row_inv: Option<&RowInvariantPlan>,
    any_trap: bool,
    avx2: bool,
    vfn_labels: &[Label],
    rodata_tables: &mut Vec<(Label, Vec<u32>)>,
) {
    let counts_work = module.counts_work();
    let budget = module.manifest.budget;
    let is_entry = kind == SimdFnKind::Entry;
    let lanes: usize = if avx2 { 8 } else { 4 };
    let vbytes: i32 = if avx2 { 32 } else { 16 };
    let vb = vbytes as u32;
    let vshift: u8 = if avx2 { 3 } else { 2 };

    let mut cursor = (plan.stack_bytes + 15) & !15;
    let mut alloc16 = |bytes: u32| -> i32 {
        cursor = (cursor + 15) & !15;
        let off = cursor as i32;
        cursor += (bytes + 15) & !15;
        off
    };

    let math_a_off = alloc16(vb);
    let math_b_off = alloc16(vb);
    let math_c_off = alloc16(vb);
    let ramp_vec_off = alloc16(vb);
    let all_ones_off = alloc16(vb);
    let trap_vec_off = alloc16(vb);
    let work_vec_off = alloc16(vb);
    let init_active_off = alloc16(vb);
    let scratch_vec_off = alloc16(vb);

    let mask_stack_base = if meta.max_cf_depth > 0 {
        alloc16((meta.max_cf_depth as u32) * (3 * vb))
    } else {
        all_ones_off
    };
    let linear_2d_off = if meta.has_inline_linear_2d {
        alloc16(17 * vb)
    } else {
        math_a_off
    };
    let linear_tmp_off = if meta.max_fallback_linear_words > 0 {
        alloc16((meta.max_fallback_linear_words as u32 * 4).max(16))
    } else {
        math_a_off
    };
    let linear_save_x_off = alloc16(vb);
    let linear_save_y_off = alloc16(vb);
    let linear_save_z_off = alloc16(vb);

    let call_arg_off = if meta.max_call_arg_lanes > 0 {
        alloc16((meta.max_call_arg_lanes as u32) * vb)
    } else {
        math_a_off
    };
    let call_ret_off = if meta.max_call_ret_lanes > 0 {
        alloc16((meta.max_call_ret_lanes as u32) * vb)
    } else {
        math_a_off
    };
    let loop_stage_off = if meta.max_loop_carried_lanes > 1 {
        alloc16((meta.max_loop_carried_lanes as u32) * vb)
    } else {
        math_a_off
    };
    let subscript_slot_off = if meta.max_subscript_lanes > 0 {
        alloc16((meta.max_subscript_lanes as u32) * vb)
    } else {
        math_a_off
    };
    let ext_save_off = if plan.max_ext_live > 0 {
        alloc16((plan.max_ext_live as u32) * vb)
    } else {
        math_a_off
    };

    let x_vec_off = alloc16(vb);
    let y_vec_off = alloc16(vb);
    let z_vec_off = alloc16(vb);
    let coord_x_off = alloc16(vb);
    let coord_y_off = alloc16(vb);
    let coord_z_off = alloc16(vb);

    // Control state slots (16-byte block: +0=vecs_rem / trap_ptr, +8=total_vecs / work_ptr).
    let ctrl_off = alloc16(16);
    let gather_ptrs_off = alloc16((lanes * 8) as u32); // `lanes` × u64 element base pointers

    let call_active_off = alloc16(vb);
    let mut loop_slots: HashMap<u32, SimdLoopSlots> = HashMap::new();
    for &lid in &meta.loop_ids {
        loop_slots.insert(
            lid,
            SimdLoopSlots {
                idx_scalar_off: alloc16(16),
                limit_scalar_off: alloc16(16),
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

    // Callee-saved GPRs & vector registers.
    let saved_gprs: &[Reg] = if is_entry {
        &[Reg::RBX, Reg::R12, Reg::R13, Reg::R14, Reg::R15]
    } else {
        &[Reg::RBX, Reg::R15]
    };

    let saved_xmms: Vec<Xmm> = if is_entry {
        if target.win64 {
            let mut v = plan.used_callee_xmms.clone();
            if any_trap && !v.contains(&TRAP_XMM) {
                v.push(TRAP_XMM);
            }
            v.push(Xmm::XMM14);
            v.push(Xmm::XMM15);
            v
        } else {
            Vec::new()
        }
    } else if plan.has_ext_calls && (avx2 || !target.win64) {
        // C-ABI calls clobber upper YMM bits on ALL OSes (and full XMM6..XMM13 on SysV).
        let end = if any_trap { 7 } else { 8 };
        CALLEE_XMMS_8[..end].to_vec()
    } else {
        plan.used_callee_xmms.clone()
    };

    // Win64 entry only preserves low 128-bit XMM6..XMM15; internal helpers preserve full YMMs.
    let save_stride: i32 = if is_entry { 16 } else { vbytes };
    let xmm_save_off = if !saved_xmms.is_empty() {
        alloc16((saved_xmms.len() as u32) * (save_stride as u32))
    } else {
        0
    };

    let push_bytes = (saved_gprs.len() as u32) * 8;
    let mut sub_bytes = (cursor + 15) & !15;
    if !(push_bytes + sub_bytes).is_multiple_of(16) {
        sub_bytes += 8;
    }

    // Entry early check: if `count < lanes`, return 0 immediately before allocating frame!
    if is_entry {
        let do_run = asm.label();
        if target.win64 {
            // Before `push rbp`, arg 4 (`count`) is at `[RSP + 40]`.
            asm.mov_rm(false, Reg::RAX, Reg::RSP, 40);
            asm.cmp_ri(false, Reg::RAX, lanes as i32);
        } else {
            asm.cmp_ri(false, Reg::R8, lanes as i32);
        }
        asm.jcc(Cc::Ae, do_run);
        asm.xor_rr(false, Reg::RAX, Reg::RAX);
        asm.ret();
        asm.bind(do_run);
    }

    // Prologue with inline 4 KiB stack probing.
    asm.push(Reg::RBP);
    asm.mov_rr(true, Reg::RBP, Reg::RSP);
    for &r in saved_gprs {
        asm.push(r);
    }
    if sub_bytes <= 4096 {
        asm.sub_ri(true, Reg::RSP, sub_bytes as i32);
    } else {
        let pages = sub_bytes / 4096;
        let rem = sub_bytes % 4096;
        asm.mov_imm32(Reg::R10, pages);
        let probe = asm.label();
        asm.bind(probe);
        asm.sub_ri(true, Reg::RSP, 4096);
        asm.mov_mr(false, Reg::RSP, 0, Reg::RAX);
        asm.sub_ri(false, Reg::R10, 1);
        asm.jcc(Cc::Ne, probe);
        if rem > 0 {
            asm.sub_ri(true, Reg::RSP, rem as i32);
        }
    }
    for (i, &xr) in saved_xmms.iter().enumerate() {
        let off = xmm_save_off + (i as i32) * save_stride;
        if avx2 {
            if is_entry {
                asm.vmovdqu128_mr(Reg::RSP, off, xr);
            } else {
                asm.vmovdqu_mr(Reg::RSP, off, xr);
            }
        } else {
            asm.movdqu_mr(Reg::RSP, off, xr);
        }
    }

    // Initialize `[0..lanes]` ramp and `[0xFFFF_FFFF; lanes]` all-ones once per invocation.
    if avx2 {
        asm.vpxor(Xmm::XMM14, Xmm::XMM14, Xmm::XMM14);
        asm.mov_imm32(Reg::R11, 1);
        asm.vpinsrd(Xmm::XMM14, Xmm::XMM14, Reg::R11, 1);
        asm.mov_imm32(Reg::R11, 2);
        asm.vpinsrd(Xmm::XMM14, Xmm::XMM14, Reg::R11, 2);
        asm.mov_imm32(Reg::R11, 3);
        asm.vpinsrd(Xmm::XMM14, Xmm::XMM14, Reg::R11, 3);
        asm.mov_imm32(Reg::R11, 4);
        asm.vmovd_xmm_r(Xmm::XMM15, Reg::R11);
        asm.mov_imm32(Reg::R11, 5);
        asm.vpinsrd(Xmm::XMM15, Xmm::XMM15, Reg::R11, 1);
        asm.mov_imm32(Reg::R11, 6);
        asm.vpinsrd(Xmm::XMM15, Xmm::XMM15, Reg::R11, 2);
        asm.mov_imm32(Reg::R11, 7);
        asm.vpinsrd(Xmm::XMM15, Xmm::XMM15, Reg::R11, 3);
        asm.vinserti128_rr(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15, 1);
        asm.vmovdqu_mr(Reg::RSP, ramp_vec_off, Xmm::XMM14);

        asm.vpcmpeqd(Xmm::XMM14, Xmm::XMM14, Xmm::XMM14);
        asm.vmovdqu_mr(Reg::RSP, all_ones_off, Xmm::XMM14);
    } else {
        asm.pxor(Xmm::XMM14, Xmm::XMM14);
        asm.mov_imm32(Reg::R11, 1);
        asm.pinsrd(Xmm::XMM14, Reg::R11, 1);
        asm.mov_imm32(Reg::R11, 2);
        asm.pinsrd(Xmm::XMM14, Reg::R11, 2);
        asm.mov_imm32(Reg::R11, 3);
        asm.pinsrd(Xmm::XMM14, Reg::R11, 3);
        asm.movdqu_mr(Reg::RSP, ramp_vec_off, Xmm::XMM14);

        asm.pcmpeqd(Xmm::XMM14, Xmm::XMM14);
        asm.movdqu_mr(Reg::RSP, all_ones_off, Xmm::XMM14);
    }

    let mut arg_lane_offsets = Vec::new();
    let bail_lbl = asm.label();
    let loop_hdr = asm.label();

    if is_entry {
        // Save pinned state: R12=ctx, R13=views, R14=params, R15=out_ptr, EBX=x_cur.
        // Put y -> R10D, z -> R11D, count -> RAX temporarily.
        if target.win64 {
            // RCX=ctx, EDX=x0, R8D=y, R9D=z, [RBP+48]=count, [RBP+56]=out0
            asm.mov_rr(true, Reg::R12, Reg::RCX);
            asm.mov_rr(false, Reg::RBX, Reg::RDX); // x_cur
            asm.mov_rr(false, Reg::R10, Reg::R8); // y
            asm.mov_rr(false, Reg::R11, Reg::R9); // z
            asm.mov_rm(false, Reg::RAX, Reg::RBP, 48); // count
            asm.mov_rm(true, Reg::R15, Reg::RBP, 56); // out_ptr
        } else {
            // RDI=ctx, ESI=x0, EDX=y, ECX=z, R8D=count, R9=out0
            asm.mov_rr(true, Reg::R12, Reg::RDI);
            asm.mov_rr(false, Reg::RBX, Reg::RSI); // x_cur
            asm.mov_rr(false, Reg::R10, Reg::RDX); // y
            asm.mov_rr(false, Reg::R11, Reg::RCX); // z
            asm.mov_rr(false, Reg::RAX, Reg::R8); // count
            asm.mov_rr(true, Reg::R15, Reg::R9); // out_ptr
        }
        asm.mov_rm(true, Reg::R13, Reg::R12, offsets::VIEWS);
        asm.mov_rm(true, Reg::R14, Reg::R12, offsets::PARAMS);

        // vecs_rem = count >> vshift, total_vecs = vecs_rem
        asm.shr_ri(false, Reg::RAX, vshift);
        asm.mov_mr(false, Reg::RSP, ctrl_off, Reg::RAX); // vecs_rem
        asm.mov_mr(false, Reg::RSP, ctrl_off + 4, Reg::RAX); // total_vecs

        // Broadcast y and z vectors (+ float versions).
        if avx2 {
            asm.vmovd_xmm_r(Xmm::XMM14, Reg::R10);
            asm.vpbroadcastd_xmm(Xmm::XMM14, Xmm::XMM14);
            asm.vmovdqu_mr(Reg::RSP, y_vec_off, Xmm::XMM14);
            asm.vcvtdq2ps(Xmm::XMM14, Xmm::XMM14);
            asm.vmovdqu_mr(Reg::RSP, coord_y_off, Xmm::XMM14);

            asm.vmovd_xmm_r(Xmm::XMM14, Reg::R11);
            asm.vpbroadcastd_xmm(Xmm::XMM14, Xmm::XMM14);
            asm.vmovdqu_mr(Reg::RSP, z_vec_off, Xmm::XMM14);
            asm.vcvtdq2ps(Xmm::XMM14, Xmm::XMM14);
            asm.vmovdqu_mr(Reg::RSP, coord_z_off, Xmm::XMM14);
        } else {
            asm.movd_xmm_r(Xmm::XMM14, Reg::R10);
            asm.pshufd(Xmm::XMM14, Xmm::XMM14, 0x00);
            asm.movdqu_mr(Reg::RSP, y_vec_off, Xmm::XMM14);
            asm.cvtdq2ps(Xmm::XMM14, Xmm::XMM14);
            asm.movdqu_mr(Reg::RSP, coord_y_off, Xmm::XMM14);

            asm.movd_xmm_r(Xmm::XMM14, Reg::R11);
            asm.pshufd(Xmm::XMM14, Xmm::XMM14, 0x00);
            asm.movdqu_mr(Reg::RSP, z_vec_off, Xmm::XMM14);
            asm.cvtdq2ps(Xmm::XMM14, Xmm::XMM14);
            asm.movdqu_mr(Reg::RSP, coord_z_off, Xmm::XMM14);
        }

        let (st_min_last, st_span, st_sub) = if avx2 {
            (7i32, 8_388_601u32, 6i32)
        } else {
            (3i32, 8_388_605u32, 2i32)
        };
        for (i, slot) in views.iter().enumerate() {
            let Some(v) = slot else { continue };
            asm.lea(Reg::R8, Reg::R13, (i as i32) * (offsets::VIEW_SIZE as i32));
            asm.mov_rm(true, Reg::RAX, Reg::R8, offsets::VIEW_WORDS);
            asm.mov_mr(true, Reg::RSP, v.words_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_BYTES);
            asm.mov_mr(false, Reg::RSP, v.element_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_COUNT);
            asm.mov_mr(false, Reg::RSP, v.count_off, Reg::RAX);

            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_WIDTH);
            asm.mov_mr(false, Reg::RSP, v.width_off, Reg::RAX);
            asm.sub_ri(false, Reg::RAX, 1);
            asm.mov_mr(false, Reg::RSP, v.last_x_off, Reg::RAX);

            asm.mov_rm(false, Reg::RCX, Reg::R8, offsets::VIEW_HEIGHT);
            asm.mov_mr(false, Reg::RSP, v.height_off, Reg::RCX);
            asm.sub_ri(false, Reg::RCX, 1);
            asm.mov_mr(false, Reg::RSP, v.last_y_off, Reg::RCX);

            // Stencil fast-path upper bound: `(last_x >= lanes-1 && last_x < 2^23 && last_y < 2^23) ? (last_x - (lanes-2)) : 0`.
            // EAX = last_x, ECX = last_y.
            asm.mov_rr(false, Reg::R9, Reg::RAX);
            asm.sub_ri(false, Reg::R9, st_min_last);
            asm.mov_imm32(Reg::RDX, st_span);
            asm.cmp_rr(false, Reg::R9, Reg::RDX);
            asm.mov_rr(false, Reg::R9, Reg::RAX);
            asm.sub_ri(false, Reg::R9, st_sub);
            asm.xor_rr(false, Reg::RDX, Reg::RDX);
            asm.cmov(false, Cc::Ae, Reg::R9, Reg::RDX);
            asm.mov_imm32(Reg::RAX, 8_388_608);
            asm.cmp_rr(false, Reg::RCX, Reg::RAX);
            asm.cmov(false, Cc::Ae, Reg::R9, Reg::RDX);
            asm.mov_mr(false, Reg::RSP, v.stencil_excl_off, Reg::R9);

            asm.mov_rm(false, Reg::RDX, Reg::R8, offsets::VIEW_DEPTH);
            asm.sub_ri(false, Reg::RDX, 1);
            asm.mov_mr(false, Reg::RSP, v.last_z_off, Reg::RDX);

            // cz = umin(z=R11D, last_z=EDX), cy = umin(y=R10D, last_y=ECX)
            asm.mov_rr(false, Reg::RAX, Reg::R11);
            asm.cmp_rr(false, Reg::RAX, Reg::RDX);
            asm.cmov(false, Cc::A, Reg::RAX, Reg::RDX);
            asm.mov_rm(false, Reg::RDX, Reg::RSP, v.height_off);
            asm.imul_rr(false, Reg::RAX, Reg::RDX);
            asm.mov_rr(false, Reg::RDX, Reg::R10);
            asm.cmp_rr(false, Reg::RDX, Reg::RCX);
            asm.cmov(false, Cc::A, Reg::RDX, Reg::RCX);
            asm.add_rr(false, Reg::RAX, Reg::RDX);
            asm.mov_rm(false, Reg::RCX, Reg::RSP, v.width_off);
            asm.imul_rr(false, Reg::RAX, Reg::RCX);
            asm.mov_mr(false, Reg::RSP, v.row_off, Reg::RAX);
        }

        // Initial `[x0, x0+1, ..., x0+lanes-1]`.
        if avx2 {
            asm.vmovd_xmm_r(Xmm::XMM14, Reg::RBX);
            asm.vpbroadcastd_xmm(Xmm::XMM14, Xmm::XMM14);
            asm.vmovdqu_rm(Xmm::XMM15, Reg::RSP, ramp_vec_off);
            asm.vpaddd(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15);
            asm.vmovdqu_mr(Reg::RSP, x_vec_off, Xmm::XMM14);

            if any_trap {
                asm.vpxor(TRAP_XMM, TRAP_XMM, TRAP_XMM);
            }
            if counts_work {
                asm.vpxor(Xmm::XMM14, Xmm::XMM14, Xmm::XMM14);
                asm.vmovdqu_mr(Reg::RSP, work_vec_off, Xmm::XMM14);
            }
        } else {
            asm.movd_xmm_r(Xmm::XMM14, Reg::RBX);
            asm.pshufd(Xmm::XMM14, Xmm::XMM14, 0x00);
            asm.movdqu_rm(Xmm::XMM15, Reg::RSP, ramp_vec_off);
            asm.paddd(Xmm::XMM14, Xmm::XMM15);
            asm.movdqu_mr(Reg::RSP, x_vec_off, Xmm::XMM14);

            if any_trap {
                asm.pxor(TRAP_XMM, TRAP_XMM);
            }
            if counts_work {
                asm.pxor(Xmm::XMM14, Xmm::XMM14);
                asm.movdqu_mr(Reg::RSP, work_vec_off, Xmm::XMM14);
            }
        }
    } else {
        // Helper ABI: RAX=arg_buf, RCX=ret_buf, RDX=active_ptr, R8=trap_ptr, R9=work_ptr.
        asm.mov_rr(true, Reg::RBX, Reg::RAX); // arg_buf
        asm.mov_rr(true, Reg::R15, Reg::RCX); // ret_buf
        asm.mov_mr(true, Reg::RSP, ctrl_off, Reg::R8); // trap_ptr
        asm.mov_mr(true, Reg::RSP, ctrl_off + 8, Reg::R9); // work_ptr

        if avx2 {
            asm.vmovdqu_rm(Xmm::XMM14, Reg::RDX, 0);
            asm.vmovdqu_mr(Reg::RSP, init_active_off, Xmm::XMM14);
            if any_trap {
                asm.vpxor(TRAP_XMM, TRAP_XMM, TRAP_XMM);
            }
            if counts_work {
                asm.vmovdqu_rm(Xmm::XMM14, Reg::R9, 0);
                asm.vmovdqu_mr(Reg::RSP, work_vec_off, Xmm::XMM14);
            }
        } else {
            asm.movdqu_rm(Xmm::XMM14, Reg::RDX, 0);
            asm.movdqu_mr(Reg::RSP, init_active_off, Xmm::XMM14);
            if any_trap {
                asm.pxor(TRAP_XMM, TRAP_XMM);
            }
            if counts_work {
                asm.movdqu_rm(Xmm::XMM14, Reg::R9, 0);
                asm.movdqu_mr(Reg::RSP, work_vec_off, Xmm::XMM14);
            }
        }

        let mut cur_arg_off = 0i32;
        for &arg_ty in &func.args {
            arg_lane_offsets.push(cur_arg_off);
            cur_arg_off += (layout::lanes(module, arg_ty).len() as i32) * vbytes;
        }

        for (i, slot) in views.iter().enumerate() {
            let Some(v) = slot else { continue };
            asm.lea(Reg::R8, Reg::R13, (i as i32) * (offsets::VIEW_SIZE as i32));
            asm.mov_rm(true, Reg::RAX, Reg::R8, offsets::VIEW_WORDS);
            asm.mov_mr(true, Reg::RSP, v.words_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_BYTES);
            asm.mov_mr(false, Reg::RSP, v.element_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_COUNT);
            asm.mov_mr(false, Reg::RSP, v.count_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_WIDTH);
            asm.mov_mr(false, Reg::RSP, v.width_off, Reg::RAX);
            asm.sub_ri(false, Reg::RAX, 1);
            asm.mov_mr(false, Reg::RSP, v.last_x_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_HEIGHT);
            asm.mov_mr(false, Reg::RSP, v.height_off, Reg::RAX);
            asm.sub_ri(false, Reg::RAX, 1);
            asm.mov_mr(false, Reg::RSP, v.last_y_off, Reg::RAX);
            asm.mov_rm(false, Reg::RAX, Reg::R8, offsets::VIEW_DEPTH);
            asm.sub_ri(false, Reg::RAX, 1);
            asm.mov_mr(false, Reg::RSP, v.last_z_off, Reg::RAX);
            asm.xor_rr(false, Reg::RAX, Reg::RAX);
            asm.mov_mr(false, Reg::RSP, v.row_off, Reg::RAX);
            asm.mov_mr(false, Reg::RSP, v.stencil_excl_off, Reg::RAX);
        }
    }

    let mut const_table_labels: HashMap<u32, (Label, usize, u32, u32)> = HashMap::new();
    let mut const_array_labels: HashMap<u32, Label> = HashMap::new();
    for (&arr_id, words) in &meta.const_arrays {
        let lbl = asm.label();
        rodata_tables.push((lbl, words.clone()));
        const_array_labels.insert(arr_id, lbl);
    }
    let mut xmm_lit_map: HashMap<u32, Label> = HashMap::new();
    let mut xmm_lits: Vec<(Label, u32)> = Vec::new();

    let mut sfx = Sfx {
        target,
        avx2,
        lanes,
        vbytes,
        module,
        safety,
        global_safe_arith: &meta.global_safe_arith,
        global_safe_div: &meta.global_safe_div,
        stencil_2d: &meta.stencil_2d,
        asm,
        xmm_lit_map: &mut xmm_lit_map,
        xmm_lits: &mut xmm_lits,
        types: &meta.types,
        uniform: &meta.uniform,
        mask_bools: &meta.mask_bools,
        vlocs: &plan.vlocs,
        aliased: &plan.aliased,
        ext_live_xmms: &plan.ext_live_xmms,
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
        math_c_off,
        ramp_vec_off,
        all_ones_off,
        trap_vec_off,
        work_vec_off,
        scratch_vec_off,
        gather_ptrs_off,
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
        // Emit row-invariant LICM preamble ONCE per scanline before `loop_hdr`.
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
                    let vd = Sfx::dst_v(d0, Xmm::XMM14);
                    sfx.v_load_m(vd, Reg::RSP, src_off);
                    sfx.commit_v(d0, vd);
                } else {
                    sfx.emit_inst(inst);
                }
            }
        }

        sfx.asm.bind(loop_hdr);
        sfx.v_load_m(Xmm::XMM14, Reg::RSP, x_vec_off);
        sfx.v_cvtdq2ps(Xmm::XMM14, Xmm::XMM14);
        sfx.v_store_m(Reg::RSP, coord_x_off, Xmm::XMM14);
        if any_trap {
            sfx.v_zero(TRAP_XMM);
        }
        if counts_work {
            sfx.v_zero(Xmm::XMM14);
            sfx.v_store_m(Reg::RSP, work_vec_off, Xmm::XMM14);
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
        // 1. Check pinned speculative trap register `XMM13`/`YMM13` BEFORE committing output/work!
        if any_trap {
            sfx.v_ptest(TRAP_XMM, TRAP_XMM);
            sfx.asm.jcc(Cc::Ne, bail_lbl);
        }

        // 2. Check vector work < threshold & accumulate into `ctx.left`.
        if counts_work {
            let threshold = entelechy_ir::WORK_BLOCK.min(budget.wrapping_add(1));
            sfx.v_load_m(Xmm::XMM14, Reg::RSP, work_vec_off);
            sfx.v_hmax_u32(Reg::RAX, Xmm::XMM14);
            sfx.asm.mov_imm32(Reg::RCX, threshold);
            sfx.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
            sfx.asm.jcc(Cc::Ae, bail_lbl);

            if avx2 {
                sfx.asm.vpextrd(Reg::RAX, Xmm::XMM14, 0);
                for lane_i in 1..4u8 {
                    sfx.asm.vpextrd(Reg::RCX, Xmm::XMM14, lane_i);
                    sfx.asm.add_rr(false, Reg::RAX, Reg::RCX);
                }
                sfx.asm.vextracti128_rr(Xmm::XMM15, Xmm::XMM14, 1);
                for lane_i in 0..4u8 {
                    sfx.asm.vpextrd(Reg::RCX, Xmm::XMM15, lane_i);
                    sfx.asm.add_rr(false, Reg::RAX, Reg::RCX);
                }
            } else {
                sfx.asm.pextrd(Reg::RAX, Xmm::XMM14, 0);
                for lane_i in 1..4u8 {
                    sfx.asm.pextrd(Reg::RCX, Xmm::XMM14, lane_i);
                    sfx.asm.add_rr(false, Reg::RAX, Reg::RCX);
                }
            }
            sfx.asm.mov_rr(false, Reg::RAX, Reg::RAX);
            sfx.asm.mov_rm(true, Reg::RCX, Reg::R12, offsets::LEFT);
            sfx.asm.add_rr(true, Reg::RCX, Reg::RAX);
            sfx.asm.mov_mr(true, Reg::R12, offsets::LEFT, Reg::RCX);
        }

        // 3. Store de-interleaved vector results (`ST1`/`ST2`/`ST4` or general scatter).
        let mut out_locs: Vec<VLoc> = Vec::new();
        for res in &func.results {
            out_locs.extend_from_slice(&plan.vlocs[res.0 as usize]);
        }
        let out_words = out_locs.len();
        sfx.emit_st_n(Reg::R15, &out_locs);

        if out_words > 0 {
            sfx.asm.add_ri(true, Reg::R15, (out_words as i32) * vbytes);
        }
        sfx.asm.add_ri(false, Reg::RBX, lanes as i32);
        sfx.v_load_m(Xmm::XMM14, Reg::RSP, x_vec_off);
        sfx.splat_u32(Xmm::XMM15, lanes as u32);
        sfx.v_add_i(Xmm::XMM14, Xmm::XMM15);
        sfx.v_store_m(Reg::RSP, x_vec_off, Xmm::XMM14);
        sfx.asm.mov_rm(false, Reg::RAX, Reg::RSP, ctrl_off);
        sfx.asm.sub_ri(false, Reg::RAX, 1);
        sfx.asm.mov_mr(false, Reg::RSP, ctrl_off, Reg::RAX);
        sfx.asm.jcc(Cc::Ne, loop_hdr);

        asm.bind(bail_lbl);
        asm.mov_rm(false, Reg::RAX, Reg::RSP, ctrl_off + 4); // total_vecs
        asm.mov_rm(false, Reg::RCX, Reg::RSP, ctrl_off); // vecs_rem
        asm.sub_rr(false, Reg::RAX, Reg::RCX);
        asm.shl_ri(false, Reg::RAX, vshift);
    } else {
        let mut out_off = 0i32;
        for res in &func.results {
            for &loc in &plan.vlocs[res.0 as usize] {
                let vr = sfx.read_v(loc, Xmm::XMM14);
                sfx.v_store_m(Reg::R15, out_off, vr);
                out_off += vbytes;
            }
        }
        if any_trap {
            sfx.asm.mov_rm(true, Reg::RAX, Reg::RSP, ctrl_off);
            sfx.v_load_m(Xmm::XMM14, Reg::RAX, 0);
            sfx.v_or(Xmm::XMM14, TRAP_XMM);
            sfx.v_store_m(Reg::RAX, 0, Xmm::XMM14);
        }
        if counts_work {
            sfx.asm.mov_rm(true, Reg::RAX, Reg::RSP, ctrl_off + 8);
            sfx.v_load_m(Xmm::XMM14, Reg::RSP, work_vec_off);
            sfx.v_store_m(Reg::RAX, 0, Xmm::XMM14);
        }
    }

    // Shared epilogue.
    for (i, &xr) in saved_xmms.iter().enumerate() {
        let off = xmm_save_off + (i as i32) * save_stride;
        if avx2 {
            if is_entry {
                asm.vmovdqu128_rm(xr, Reg::RSP, off);
            } else {
                asm.vmovdqu_rm(xr, Reg::RSP, off);
            }
        } else {
            asm.movdqu_rm(xr, Reg::RSP, off);
        }
    }
    asm.add_ri(true, Reg::RSP, sub_bytes as i32);
    for &r in saved_gprs.iter().rev() {
        asm.pop(r);
    }
    asm.pop(Reg::RBP);
    if is_entry && avx2 {
        asm.vzeroupper();
    }
    asm.ret();

    // Emit per-function RIP-relative literal pool right after epilogue:
    // - AVX2: 4-byte-aligned 32-bit scalar literals via `VBROADCASTSS ymm, [rip + lit]`.
    // - SSE4.1: 16-byte-aligned 128-bit literals via `MOVUPS xmm, [rip + lit]`.
    if !xmm_lits.is_empty() {
        if avx2 {
            asm.align_zero(4);
            for (lbl, bits) in xmm_lits {
                asm.bind(lbl);
                asm.emit_u32(bits);
            }
        } else {
            asm.align_zero(16);
            for (lbl, bits) in xmm_lits {
                asm.bind(lbl);
                for _ in 0..4 {
                    asm.emit_u32(bits);
                }
            }
        }
    }
}

struct Sfx<'a> {
    target: X64Target,
    avx2: bool,
    lanes: usize,
    vbytes: i32,
    module: &'a Module,
    safety: &'a entelechy_ir::proof::FunctionSafety,
    global_safe_arith: &'a HashSet<u32>,
    global_safe_div: &'a HashSet<u32>,
    stencil_2d: &'a HashMap<u32, (i32, i32)>,
    asm: &'a mut Asm,
    xmm_lit_map: &'a mut HashMap<u32, Label>,
    xmm_lits: &'a mut Vec<(Label, u32)>,
    types: &'a [Type],
    uniform: &'a [bool],
    mask_bools: &'a [bool],
    vlocs: &'a [Vec<VLoc>],
    aliased: &'a [bool],
    ext_live_xmms: &'a HashMap<u32, Vec<Xmm>>,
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
    math_c_off: i32,
    ramp_vec_off: i32,
    all_ones_off: i32,
    trap_vec_off: i32,
    work_vec_off: i32,
    scratch_vec_off: i32,
    gather_ptrs_off: i32,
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
        let ty = inst.ty;
        let dst = self.vlocs[id].clone();

        match &inst.op {
            Op::Const(value) => {
                if dst.iter().all(|l| matches!(l, VLoc::Const32(_))) {
                    return;
                }
                for (&loc, word) in dst.iter().zip(value.words()) {
                    let vd = Self::dst_v(loc, Xmm::XMM14);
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
                        .mov_rm(false, Reg::RAX, Reg::R14, byte_off + (k as i32) * 4);
                    let vd = Self::dst_v(loc, Xmm::XMM14);
                    self.v_bcast_r32(vd, Reg::RAX);
                    self.commit_v(loc, vd);
                }
            }
            Op::Arg(index) => {
                debug_assert!(!self.is_entry);
                let base = self.arg_lane_offsets[*index as usize];
                let vbytes = self.vbytes;
                for (k, &loc) in dst.iter().enumerate() {
                    let vd = Self::dst_v(loc, Xmm::XMM14);
                    self.v_load_m(vd, Reg::RBX, base + (k as i32) * vbytes);
                    self.commit_v(loc, vd);
                }
            }
            Op::Coord => {
                let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                self.v_load_m(d0, Reg::RSP, self.coord_x_off);
                self.commit_v(dst[0], d0);
                let d1 = Self::dst_v(dst[1], Xmm::XMM14);
                self.v_load_m(d1, Reg::RSP, self.coord_y_off);
                self.commit_v(dst[1], d1);
                if ty == Type::Vec3 {
                    let d2 = Self::dst_v(dst[2], Xmm::XMM14);
                    self.v_load_m(d2, Reg::RSP, self.coord_z_off);
                    self.commit_v(dst[2], d2);
                }
            }
            Op::Element => {
                self.v_load_m(Xmm::XMM14, Reg::RSP, self.z_vec_off);
                self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::HEIGHT);
                self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_load_m(Xmm::XMM15, Reg::RSP, self.y_vec_off);
                self.v_add_i(Xmm::XMM14, Xmm::XMM15);
                self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::WIDTH);
                self.v_bcast_r32(Xmm::XMM15, Reg::RAX);
                self.v_mul_i(Xmm::XMM14, Xmm::XMM15);
                self.v_load_m(Xmm::XMM15, Reg::RSP, self.x_vec_off);
                self.v_add_i(Xmm::XMM14, Xmm::XMM15);
                self.commit_v(dst[0], Xmm::XMM14);
            }
            Op::Domain => {
                self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::WIDTH);
                let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                self.v_bcast_r32(d0, Reg::RAX);
                if ty == Type::Int {
                    self.commit_v(dst[0], d0);
                } else {
                    self.v_cvtdq2ps(d0, d0);
                    self.commit_v(dst[0], d0);
                    self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::HEIGHT);
                    let d1 = Self::dst_v(dst[1], Xmm::XMM14);
                    self.v_bcast_r32(d1, Reg::RAX);
                    self.v_cvtdq2ps(d1, d1);
                    self.commit_v(dst[1], d1);
                    if ty == Type::Vec3 {
                        self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::DEPTH);
                        let d2 = Self::dst_v(dst[2], Xmm::XMM14);
                        self.v_bcast_r32(d2, Reg::RAX);
                        self.v_cvtdq2ps(d2, d2);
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
                let (a0, a1) = if self.target.win64 {
                    (Reg::RCX, Reg::RDX)
                } else {
                    (Reg::RDI, Reg::RSI)
                };
                self.asm.mov_rr(true, a0, Reg::R12);
                self.asm.xor_rr(false, a1, a1);
                self.call_ext(inst.id.0, crate::entelechy_jit_button as *const () as usize);
                let vd = Self::dst_v(dst[0], Xmm::XMM14);
                self.v_bcast_r32(vd, Reg::RAX);
                self.commit_v(dst[0], vd);
            }
            Op::Key(code) | Op::Button(code) | Op::Typed(code) => {
                let addr = match inst.op {
                    Op::Key(_) => crate::entelechy_jit_key as *const () as usize,
                    Op::Button(_) => crate::entelechy_jit_button as *const () as usize,
                    _ => crate::entelechy_jit_typed as *const () as usize,
                };
                let (a0, a1) = if self.target.win64 {
                    (Reg::RCX, Reg::RDX)
                } else {
                    (Reg::RDI, Reg::RSI)
                };
                let c_loc = self.vlocs[code.0 as usize][0];
                if self.uniform[code.0 as usize] {
                    match c_loc {
                        VLoc::Const32(bits) => self.asm.mov_imm32(a1, bits),
                        _ => {
                            let vc = self.read_v(c_loc, Xmm::XMM14);
                            self.v_extract_lane0(a1, vc);
                        }
                    }
                    self.asm.mov_rr(true, a0, Reg::R12);
                    self.call_ext(inst.id.0, addr);
                    let vd = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_bcast_r32(vd, Reg::RAX);
                    self.commit_v(dst[0], vd);
                } else {
                    let vc = self.read_v(c_loc, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_a_off, vc);
                    for lane_i in 0..self.lanes as i32 {
                        self.asm
                            .mov_rm(false, a1, Reg::RSP, self.math_a_off + lane_i * 4);
                        self.asm.mov_rr(true, a0, Reg::R12);
                        self.call_ext(inst.id.0, addr);
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, Reg::RAX);
                    }
                    let vd = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_load_m(vd, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[0], vd);
                }
            }
            Op::Stick(which) => {
                let w_loc = self.vlocs[which.0 as usize][0];
                if self.uniform[which.0 as usize] {
                    match w_loc {
                        VLoc::Const32(bits) => self.asm.mov_imm32(Reg::RAX, bits),
                        _ => {
                            let vw = self.read_v(w_loc, Xmm::XMM14);
                            self.v_extract_lane0(Reg::RAX, vw);
                        }
                    }
                    let oob = self.asm.label();
                    let done = self.asm.label();
                    self.asm.cmp_ri(false, Reg::RAX, 3);
                    self.asm.jcc(Cc::Ae, oob);
                    self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                    self.asm
                        .lea_sib(Reg::RDX, Reg::R12, Reg::RAX, 3, offsets::STICKS);
                    self.asm.mov_rm(false, Reg::RCX, Reg::RDX, 0);
                    self.asm.mov_rm(false, Reg::R8, Reg::RDX, 4);
                    self.asm.jmp(done);
                    self.asm.bind(oob);
                    self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
                    self.asm.xor_rr(false, Reg::R8, Reg::R8);
                    self.asm.bind(done);
                    let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_bcast_r32(d0, Reg::RCX);
                    self.commit_v(dst[0], d0);
                    let d1 = Self::dst_v(dst[1], Xmm::XMM14);
                    self.v_bcast_r32(d1, Reg::R8);
                    self.commit_v(dst[1], d1);
                } else {
                    let vw = self.read_v(w_loc, Xmm::XMM0);
                    self.v_store_m(Reg::RSP, self.scratch_vec_off, vw);
                    self.v_zero(Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_a_off, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.math_b_off, Xmm::XMM14);
                    for lane_i in 0..self.lanes as i32 {
                        let skip = self.asm.label();
                        self.asm.mov_rm(
                            false,
                            Reg::RAX,
                            Reg::RSP,
                            self.scratch_vec_off + lane_i * 4,
                        );
                        self.asm.cmp_ri(false, Reg::RAX, 3);
                        self.asm.jcc(Cc::Ae, skip);
                        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                        self.asm
                            .lea_sib(Reg::RDX, Reg::R12, Reg::RAX, 3, offsets::STICKS);
                        self.asm.mov_rm(false, Reg::RCX, Reg::RDX, 0);
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_a_off + lane_i * 4, Reg::RCX);
                        self.asm.mov_rm(false, Reg::RCX, Reg::RDX, 4);
                        self.asm
                            .mov_mr(false, Reg::RSP, self.math_b_off + lane_i * 4, Reg::RCX);
                        self.asm.bind(skip);
                    }
                    let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                    self.v_load_m(d0, Reg::RSP, self.math_a_off);
                    self.commit_v(dst[0], d0);
                    let d1 = Self::dst_v(dst[1], Xmm::XMM15);
                    self.v_load_m(d1, Reg::RSP, self.math_b_off);
                    self.commit_v(dst[1], d1);
                }
            }
            Op::Subscript(array, index) => self.emit_subscript(*array, *index, &dst),
            Op::Count(input) => {
                let v = self.views[*input as usize].expect("settled view");
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.count_off);
                let vd = Self::dst_v(dst[0], Xmm::XMM14);
                self.v_bcast_r32(vd, Reg::RAX);
                self.commit_v(dst[0], vd);
            }
            Op::Size(input) => {
                let v = self.views[*input as usize].expect("settled view");
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.width_off);
                let d0 = Self::dst_v(dst[0], Xmm::XMM14);
                self.v_bcast_r32(d0, Reg::RAX);
                if ty == Type::Int {
                    self.commit_v(dst[0], d0);
                } else {
                    self.v_cvtdq2ps(d0, d0);
                    self.commit_v(dst[0], d0);
                    self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.height_off);
                    let d1 = Self::dst_v(dst[1], Xmm::XMM14);
                    self.v_bcast_r32(d1, Reg::RAX);
                    self.v_cvtdq2ps(d1, d1);
                    self.commit_v(dst[1], d1);
                    if ty == Type::Vec3 {
                        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, v.last_z_off);
                        self.asm.add_ri(false, Reg::RAX, 1);
                        let d2 = Self::dst_v(dst[2], Xmm::XMM14);
                        self.v_bcast_r32(d2, Reg::RAX);
                        self.v_cvtdq2ps(d2, d2);
                        self.commit_v(dst[2], d2);
                    }
                }
            }
            Op::Construct(parts) => {
                for (k, part) in parts.iter().enumerate() {
                    let s = self.vlocs[part.0 as usize][0];
                    let vr = self.read_v(s, Xmm::XMM14);
                    if matches!(self.types[part.0 as usize], Type::Int | Type::Bool) {
                        let vd = Self::dst_v(dst[k], Xmm::XMM14);
                        self.v_cvtdq2ps(vd, vr);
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
                            let va = self.read_v(s, Xmm::XMM15);
                            self.v_zero(Xmm::XMM14);
                            self.v_sub_i(Xmm::XMM14, va);
                            if !safe {
                                self.splat_u32(Xmm::XMM0, 0x8000_0000);
                                self.v_cmpeq_i(Xmm::XMM0, va);
                                self.v_mov(Xmm::XMM15, Xmm::XMM0);
                                self.record_trap_mask(Xmm::XMM15);
                            }
                            self.commit_v(d, Xmm::XMM14);
                        }
                    }
                    UnaryOp::Neg => {
                        for (&d, &s) in dst.iter().zip(&wa) {
                            self.load_v(Xmm::XMM14, s);
                            self.splat_u32(Xmm::XMM15, 0x8000_0000);
                            self.v_xor_f(Xmm::XMM14, Xmm::XMM15);
                            self.commit_v(d, Xmm::XMM14);
                        }
                    }
                    UnaryOp::Not => {
                        self.load_v(Xmm::XMM14, wa[0]);
                        if self.mask_bools[id] {
                            self.v_all_ones(Xmm::XMM15);
                            self.v_xor(Xmm::XMM14, Xmm::XMM15);
                        } else {
                            self.v_zero(Xmm::XMM15);
                            self.v_cmpeq_i(Xmm::XMM14, Xmm::XMM15);
                            self.v_ushr_i(Xmm::XMM14, 31);
                        }
                        self.commit_v(dst[0], Xmm::XMM14);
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
                let vi = self.read_v(idx_loc, Xmm::XMM14);
                self.commit_v(dst[0], vi);
            }
            Op::Spend(loop_id) => {
                let ran_loc = self.loop_ran[&loop_id.0];
                self.load_v(Xmm::XMM14, ran_loc);
                if self.counts_work {
                    if self.predicated {
                        let va = self.read_v(self.cur_active, Xmm::XMM15);
                        self.v_and(Xmm::XMM14, va);
                    }
                    self.v_load_m(Xmm::XMM15, Reg::RSP, self.work_vec_off);
                    self.v_add_i(Xmm::XMM15, Xmm::XMM14);
                    self.v_store_m(Reg::RSP, self.work_vec_off, Xmm::XMM15);
                }
                self.commit_v(dst[0], Xmm::XMM14);
            }
            Op::Look => {
                if self.counts_work {
                    let threshold = entelechy_ir::WORK_BLOCK.min(self.budget.wrapping_add(1));
                    self.v_load_m(Xmm::XMM14, Reg::RSP, self.work_vec_off);
                    self.v_hmax_u32(Reg::RAX, Xmm::XMM14);
                    self.asm.mov_imm32(Reg::RCX, threshold);
                    self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
                    if self.is_entry {
                        self.asm.jcc(Cc::Ae, self.bail_lbl);
                    } else {
                        let ok = self.asm.label();
                        self.asm.jcc(Cc::B, ok);
                        self.v_all_ones(TRAP_XMM);
                        self.asm.bind(ok);
                    }
                }
                let vd = Self::dst_v(dst[0], Xmm::XMM14);
                self.v_zero(vd);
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
        self.asm.mov_rm(false, Reg::RAX, Reg::R12, offset);
        let vd = Self::dst_v(dst, Xmm::XMM14);
        self.v_bcast_r32(vd, Reg::RAX);
        self.commit_v(dst, vd);
    }
}
