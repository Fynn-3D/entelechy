//! Full Entelechy IR -> x86-64 scalar native compiler (SysV AMD64 & Win64 ABI).
//!
//! Compiles all 6 execution modes (`Map`, `Group`, `Scan`, `Reduce`, `Prefix`,
//! `Scatter`) directly to x86-64 + SSE4.2 machine code with zero third-party
//! compiler dependencies. Uses [`super::regalloc`] linear-scan allocation,
//! pinned callee-saved hardware registers (`R12=ctx`, `R13=views`, `R14=params`,
//! `R15=out`), `SafetyFacts` check elision with out-of-line cold trap stubs,
//! branchless `ConstMatchTable` RIP-relative rodata LUTs, RIP-relative jump
//! tables, settled view hoisting, inline wide/narrow `Op::Put` dirty-page
//! tracking, and single-instruction `LOCK XADD` work accounting.

use std::collections::{HashMap, HashSet};

use entelechy_abi::{Encoding, Type};
use entelechy_ir::{Function, Instruction, Mode, Module, Op, Validated};

use super::asm::{Asm, Cc, Label, Reg, X64Target, Xmm};
use super::ops;
use super::regalloc::{
    self, ClobberMask, Loc, RegPlan, emit_parallel_moves, load_fpr, load_gpr, store_gpr,
};
use super::simd;
use crate::failure;
use crate::frame;
use crate::layout::{
    self, Lane, byte_offsets, byte_size, const_match_table, field_offset, holds_wide,
};
use crate::native::analysis::{
    RowInvariantPlan, collect_constants, collect_global_safe_ints, collect_row_invariant,
    collect_types, count_value_uses, pure_row_inv_functions, scalar_if_is_select_safe,
};
#[cfg(target_arch = "x86_64")]
use crate::native::mem::CodeArena;
use crate::native::object::RawNativeCode;
use crate::offsets;

/// Compiled native x86-64 image for one [`Validated`] module.
#[cfg(target_arch = "x86_64")]
pub(crate) struct NativeCode {
    pub(crate) arena: CodeArena,
    pub(crate) entry: usize,
    pub(crate) entry_simd: Option<usize>,
    pub(crate) init: Option<usize>,
    pub(crate) merge: Option<usize>,
    pub(crate) elided_checks: usize,
    pub(crate) const_match_tables: usize,
    pub(crate) simd_outcome: simd::NativeSimdOutcome,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FnKind {
    Function(usize),
    Init,
    Map,
    Scan,
    Merge,
}

/// Private helper calling convention: 4 GPR arg regs + 6 XMM arg regs.
const HELPER_ARG_GPRS: [Reg; 4] = [Reg::RCX, Reg::RDX, Reg::R8, Reg::R9];
const HELPER_ARG_XMMS: [Xmm; 6] = [
    Xmm::XMM0,
    Xmm::XMM1,
    Xmm::XMM2,
    Xmm::XMM3,
    Xmm::XMM4,
    Xmm::XMM5,
];

/// Per-function compilation state shared with [`super::ops`].
pub(crate) struct Fx<'a> {
    pub(crate) target: X64Target,
    pub(crate) module: &'a Module,
    pub(crate) safety: &'a entelechy_ir::proof::FunctionSafety,
    pub(crate) asm: &'a mut Asm,
    pub(crate) plan: RegPlan,
    pub(crate) types: Vec<Type>,
    pub(crate) use_counts: Vec<u32>,
    pub(crate) fn_labels: &'a [Label],
    pub(crate) fn_reg_return: &'a [bool],
    pub(crate) fn_uses_work: &'a [bool],
    pub(crate) epilogue: Label,

    pub(crate) scratch_off: i32,
    pub(crate) call_out_off: i32,
    pub(crate) call_arg_off: i32,
    pub(crate) subscript_tmp_off: i32,

    pub(crate) coords: Option<CoordSlots>,
    pub(crate) loops: Vec<(Vec<(Loc, Lane)>, Loc)>,
    pub(crate) scan_state: Option<(Vec<(Loc, Lane)>, Loc)>,
    pub(crate) arg_locs: Vec<Vec<(Loc, Lane)>>,
    pub(crate) direct_args: HashSet<u32>,
    pub(crate) settled_views: Vec<Option<SettledViewSlots>>,
    pub(crate) light_views: Vec<Option<LightViewSlots>>,

    pub(crate) budget: Option<u32>,
    pub(crate) work_slots: Option<(i32, i32, i32)>,
    pub(crate) group: Option<GroupSlots>,
    pub(crate) running_lane_off: Option<i32>,

    pub(crate) constants: HashMap<u32, Vec<u32>>,
    pub(crate) const_array_labels: HashMap<u32, Label>,
    pub(crate) cold_stubs: Vec<(Label, Label, u32)>,
    pub(crate) rodata_tables: Vec<(Label, Vec<u32>)>,
    pub(crate) jump_tables: Vec<(Label, Vec<Label>)>,

    pub(crate) may_fail: bool,
    pub(crate) elided_checks: usize,
    pub(crate) const_match_tables: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct CoordSlots {
    pub(crate) x_off: i32,
    pub(crate) y_off: i32,
    pub(crate) z_off: i32,
}

#[derive(Clone, Copy)]
pub(crate) struct SettledViewSlots {
    pub(crate) words_off: i32,
    pub(crate) end_off: i32,
    pub(crate) at_off: i32,
    pub(crate) element_off: i32,
    pub(crate) last_x_off: i32,
    pub(crate) last_y_off: i32,
    pub(crate) last_z_off: i32,
    pub(crate) width_off: i32,
    pub(crate) height_off: i32,
    pub(crate) count_off: i32,
    pub(crate) last_elem_off: i32,
    pub(crate) needs_sample: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct LightGridSlots {
    pub(crate) width_off: i32,
    pub(crate) height_off: i32,
    pub(crate) last_x_off: i32,
    pub(crate) last_y_off: i32,
    pub(crate) last_z_off: i32,
}

#[derive(Clone, Copy)]
pub(crate) struct LightViewSlots {
    pub(crate) words_off: i32,
    pub(crate) changed_bits_off: i32,
    pub(crate) count_off: i32,
    pub(crate) last_elem_off: i32,
    pub(crate) element_off: i32,
    pub(crate) grid: Option<LightGridSlots>,
}

#[derive(Clone, Copy)]
pub(crate) struct GroupSlots {
    pub(crate) size: u32,
    pub(crate) work_off: i32,
    pub(crate) seen_off: i32,
    pub(crate) failed_off: i32,
    pub(crate) held_off: i32,
    pub(crate) first_off: i32,
    pub(crate) lane_off: i32,
    pub(crate) lane_x_off: i32,
    pub(crate) lane_y_off: i32,
    pub(crate) lane_z_off: i32,
}

/// Compiles a complete [`Validated`] module into a native x86-64 [`NativeCode`] arena.
#[cfg(target_arch = "x86_64")]
pub(crate) fn compile_module(module: &Validated) -> Result<NativeCode, String> {
    let raw = compile_module_raw(module, X64Target::host(), false)?;
    let arena = CodeArena::from_bytes(&raw.bytes)?;
    let entry = arena.addr_at(raw.entry_off);
    let entry_simd = raw.entry_simd_off.map(|off| arena.addr_at(off));
    let init = raw.init_off.map(|off| arena.addr_at(off));
    let merge = raw.merge_off.map(|off| arena.addr_at(off));

    Ok(NativeCode {
        arena,
        entry,
        entry_simd,
        init,
        merge,
        elided_checks: raw.elided_checks,
        const_match_tables: raw.const_match_tables,
        simd_outcome: simd::NativeSimdOutcome {
            loss: raw.simd_loss,
            pass: raw.simd_pass,
            reason: raw.simd_reason,
            elided_checks_extra: None,
        },
    })
}

/// Compiles a complete [`Validated`] module into raw x86-64 machine code (JIT or AOT).
pub(crate) fn compile_module_raw(
    module: &Validated,
    target: X64Target,
    aot: bool,
) -> Result<RawNativeCode, String> {
    let safety = entelechy_ir::proof::derive_safety_facts(module);
    let fn_uses_work = functions_use_work(module);
    let fn_reg_return: Vec<bool> = module
        .functions
        .iter()
        .map(|f| layout::lanes(module, f.result_type()).len() == 1)
        .collect();

    let pair_words = match module.manifest.mode {
        Mode::Scatter { base, .. } => {
            module.manifest.inputs[base as usize]
                .ty
                .schema
                .value_words()
                + 3
        }
        _ => 0,
    };
    let max_stride = module
        .manifest
        .inputs
        .iter()
        .map(|p| p.ty.schema.value_words())
        .max()
        .unwrap_or(1)
        .max(pair_words)
        .max(1);

    let mut asm = if aot { Asm::new_aot() } else { Asm::new() };
    let fn_labels: Vec<Label> = (0..module.functions.len()).map(|_| asm.label()).collect();

    let mut measured = frame::Measured {
        functions: Vec::with_capacity(module.functions.len()),
        entry: 0,
        init: 0,
        merge: 0,
    };
    let mut elided_checks = 0usize;
    let mut const_match_tables = 0usize;

    // 1. Helper functions in dependency order (recording exact IPRA clobber masks).
    let mut fn_clobbers: Vec<ClobberMask> = Vec::with_capacity(module.functions.len());
    for (idx, func) in module.functions.iter().enumerate() {
        asm.align(16);
        asm.bind(fn_labels[idx]);
        let stats = compile_function(
            target,
            module,
            func,
            &safety.functions[idx],
            FnKind::Function(idx),
            &mut asm,
            &fn_labels,
            &fn_reg_return,
            &fn_uses_work,
            &fn_clobbers,
            max_stride,
            None,
        )?;
        // Include incoming argument registers written by `emit_call` before `CALL`.
        let mut mask = stats.clobbered;
        let mut next_g = 0usize;
        let mut next_f = 0usize;
        let mut has_ovf = false;
        for &arg_ty in &func.args {
            for lane in layout::lanes(module, arg_ty) {
                if lane.is_float() {
                    if next_f < HELPER_ARG_XMMS.len() {
                        mask.fprs |= 1u32 << HELPER_ARG_XMMS[next_f].0;
                        next_f += 1;
                    } else {
                        has_ovf = true;
                    }
                } else if next_g < HELPER_ARG_GPRS.len() {
                    mask.gprs |= 1u32 << HELPER_ARG_GPRS[next_g].0;
                    next_g += 1;
                } else {
                    has_ovf = true;
                }
            }
        }
        if has_ovf {
            mask.gprs |= 1u32 << Reg::R10.0;
        }
        if !fn_reg_return[idx] {
            mask.gprs |= 1u32 << Reg::R11.0;
        } else if layout::lanes(module, func.result_type())[0].is_float() {
            mask.fprs |= 1u32 << Xmm::XMM0.0;
        } else {
            mask.gprs |= 1u32 << Reg::RAX.0;
        }
        fn_clobbers.push(mask);
        measured.functions.push(stats.frame_bytes);
        elided_checks += stats.elided_checks;
        const_match_tables += stats.const_match_tables;
    }

    // 2. Entry point.
    asm.align(16);
    let entry_off = asm.pos();
    let entry_kind = if module.manifest.mode == Mode::Scan {
        FnKind::Scan
    } else {
        FnKind::Map
    };
    let entry_row_inv = if module.manifest.mode == Mode::Map {
        let mut entry_types = vec![Type::Float; module.entry.slot_count()];
        collect_types(&module.entry.body, &mut entry_types);
        let (ga, gd) = collect_global_safe_ints(module, &module.entry, &entry_types);
        let pure_fns = pure_row_inv_functions(module, &safety);
        let plan = collect_row_invariant(
            module,
            &module.entry,
            &safety.entry,
            &ga,
            &gd,
            &pure_fns,
            &entry_types,
            256,
        );
        (!plan.hoisted.is_empty()).then_some(plan)
    } else {
        None
    };
    let entry_stats = compile_function(
        target,
        module,
        &module.entry,
        &safety.entry,
        entry_kind,
        &mut asm,
        &fn_labels,
        &fn_reg_return,
        &fn_uses_work,
        &fn_clobbers,
        max_stride,
        entry_row_inv.as_ref(),
    )?;
    measured.entry = entry_stats.frame_bytes;
    elided_checks += entry_stats.elided_checks;
    const_match_tables += entry_stats.const_match_tables;

    // 3. Scan `init`.
    let init_off = if module.manifest.mode == Mode::Scan
        && let Some(init_fn) = &module.init
    {
        asm.align(16);
        let off = asm.pos();
        let stats = compile_function(
            target,
            module,
            init_fn,
            &safety.init,
            FnKind::Init,
            &mut asm,
            &fn_labels,
            &fn_reg_return,
            &fn_uses_work,
            &fn_clobbers,
            max_stride,
            None,
        )?;
        measured.init = stats.frame_bytes;
        elided_checks += stats.elided_checks;
        const_match_tables += stats.const_match_tables;
        Some(off)
    } else {
        None
    };

    // 4. Reduction `merge`.
    let merge_off = if module.manifest.mode == Mode::Reduce
        && let Some(merge_fn) = &module.merge
    {
        asm.align(16);
        let off = asm.pos();
        let stats = compile_function(
            target,
            module,
            merge_fn,
            &safety.merge,
            FnKind::Merge,
            &mut asm,
            &fn_labels,
            &fn_reg_return,
            &fn_uses_work,
            &fn_clobbers,
            max_stride,
            None,
        )?;
        measured.merge = stats.frame_bytes;
        elided_checks += stats.elided_checks;
        const_match_tables += stats.const_match_tables;
        Some(off)
    } else {
        None
    };

    // 5. Enforce thread stack frame budget.
    if let Some(reason) = frame::refusal(module, Some(&measured)) {
        return Err(reason);
    }

    // 6. Optional 8-wide AVX2 / 4-wide SSE4.1 SIMD entry for eligible
    //    data-parallel modes (`Map`, `Reduce`, `Prefix`, non-`emit` `Scatter`).
    let (entry_simd_off, simd_outcome) = if matches!(
        module.manifest.mode,
        Mode::Map | Mode::Reduce | Mode::Prefix { .. } | Mode::Scatter { .. }
    ) {
        simd::compile_simd_into(&mut asm, module, &safety, target)
    } else {
        (None, simd::NativeSimdOutcome::not_map())
    };

    let (bytes, relocs) = asm.finish_with_relocs()?;
    let simd_outgrown = simd_outcome.loss == Some("simd_frame_budget");
    Ok(RawNativeCode {
        bytes,
        relocs,
        entry_off,
        entry_simd_off,
        init_off,
        merge_off,
        elided_checks,
        const_match_tables,
        simd_pass: simd_outcome.pass,
        simd_loss: simd_outcome.loss,
        simd_reason: simd_outcome.reason,
        simd_outgrown,
    })
}

struct FnStats {
    frame_bytes: usize,
    elided_checks: usize,
    const_match_tables: usize,
    clobbered: ClobberMask,
}

#[allow(clippy::too_many_arguments)]
fn compile_function(
    target: X64Target,
    module: &Module,
    function: &Function,
    safety: &entelechy_ir::proof::FunctionSafety,
    kind: FnKind,
    asm: &mut Asm,
    fn_labels: &[Label],
    fn_reg_return: &[bool],
    fn_uses_work: &[bool],
    fn_clobbers: &[ClobberMask],
    max_stride: usize,
    row_inv: Option<&RowInvariantPlan>,
) -> Result<FnStats, String> {
    let free_r14 = module.manifest.params.is_empty();
    let free_r15 = matches!(kind, FnKind::Function(idx) if fn_reg_return[idx]);
    let mut plan = regalloc::allocate(
        target,
        module,
        function,
        row_inv,
        fn_clobbers,
        free_r14,
        free_r15,
    );
    let slots = function.slot_count();
    let mut types = vec![Type::Float; slots];
    collect_types(&function.body, &mut types);
    let mut use_counts = vec![0u32; slots];
    count_value_uses(&function.body, &function.results, &mut use_counts);

    let mut local_cursor = plan.local_bytes;
    let mut alloc_slot = |bytes: u32, align: u32| -> i32 {
        let mask = align - 1;
        local_cursor = (local_cursor + mask) & !mask;
        let off = local_cursor as i32;
        local_cursor += bytes;
        off
    };

    // Scratch buffer (at least 16 bytes for `emit_float_grid_index`, `emit_put`, `emit`).
    let scratch_off = if !matches!(kind, FnKind::Function(_))
        || function_needs_scratch(module, &function.body, &types)
    {
        alloc_slot((max_stride as u32 * 4).max(16), 8)
    } else {
        0
    };

    let (max_call_ret_bytes, max_call_ovf_bytes) = max_call_buffers(module, &function.body);
    let call_out_off = if max_call_ret_bytes > 0 {
        alloc_slot(max_call_ret_bytes, 8)
    } else {
        scratch_off
    };
    let call_arg_off = if max_call_ovf_bytes > 0 {
        alloc_slot(max_call_ovf_bytes, 8)
    } else {
        scratch_off
    };

    let max_sub_bytes = max_subscript_bytes(module, &function.body, &types, &plan.values);
    let subscript_tmp_off = if max_sub_bytes > 0 {
        alloc_slot(max_sub_bytes, 8)
    } else {
        scratch_off
    };

    let budget = module.counts_work().then_some(module.manifest.budget);
    let work_slots = budget.map(|_| {
        let c = alloc_slot(4, 4);
        let n = alloc_slot(4, 4);
        let s = alloc_slot(4, 4);
        (c, n, s)
    });

    let group_size = match (kind, module.manifest.mode) {
        (FnKind::Map, Mode::Group { size }) => Some(size),
        _ => None,
    };

    let map_slots = if kind == FnKind::Map {
        let x0_off = alloc_slot(4, 4);
        let x_off = alloc_slot(4, 4);
        let y_off = alloc_slot(4, 4);
        let z_off = alloc_slot(4, 4);
        let count_off = alloc_slot(4, 4);
        let taken_off = alloc_slot(4, 4);
        Some((x0_off, x_off, y_off, z_off, count_off, taken_off))
    } else {
        None
    };

    let scan_slots = if kind == FnKind::Scan {
        let idx_off = alloc_slot(4, 4);
        let zero_off = alloc_slot(4, 4);
        let carried_lanes = layout::lanes(module, function.result_type());
        let carried_bytes = byte_size(&carried_lanes).max(4);
        let carried_base = alloc_slot(carried_bytes, 8);
        let mut carried_locs = Vec::with_capacity(carried_lanes.len());
        let mut off = 0i32;
        for &lane in &carried_lanes {
            carried_locs.push((Loc::Stack(carried_base + off), lane));
            off += lane.bytes() as i32;
        }
        Some((idx_off, zero_off, carried_locs))
    } else {
        None
    };

    let group_slots = group_size.map(|size| {
        let work_off = alloc_slot(size * 4, 4);
        let seen_off = alloc_slot(size * 4, 4);
        let failed_off = alloc_slot(size * 4, 4);
        let held_off = alloc_slot(12, 4);
        let first_off = alloc_slot(4, 4);
        let lane_off = alloc_slot(4, 4);
        let lane_x_off = alloc_slot(4, 4);
        let lane_y_off = alloc_slot(4, 4);
        let lane_z_off = alloc_slot(4, 4);
        GroupSlots {
            size,
            work_off,
            seen_off,
            failed_off,
            held_off,
            first_off,
            lane_off,
            lane_x_off,
            lane_y_off,
            lane_z_off,
        }
    });

    let mut settled_views = vec![None; module.manifest.inputs.len()];
    if kind == FnKind::Map && group_size.is_none() {
        let mut read_inputs = HashSet::new();
        let mut sample_inputs = HashSet::new();
        collect_read_inputs(&function.body, &mut read_inputs, &mut sample_inputs);
        for (i, slot) in settled_views.iter_mut().enumerate() {
            if read_inputs.contains(&(i as u32)) {
                let needs_sample = sample_inputs.contains(&(i as u32));
                *slot = Some(SettledViewSlots {
                    words_off: alloc_slot(8, 8),
                    end_off: if needs_sample { alloc_slot(8, 8) } else { 0 },
                    at_off: if needs_sample { alloc_slot(8, 8) } else { 0 },
                    element_off: alloc_slot(4, 4),
                    last_x_off: alloc_slot(4, 4),
                    last_y_off: alloc_slot(4, 4),
                    last_z_off: alloc_slot(4, 4),
                    width_off: alloc_slot(4, 4),
                    height_off: alloc_slot(4, 4),
                    count_off: alloc_slot(4, 4),
                    last_elem_off: alloc_slot(4, 4),
                    needs_sample,
                });
            }
        }
    }

    let mut light_views = vec![None; module.manifest.inputs.len()];
    if matches!(kind, FnKind::Scan | FnKind::Function(_)) {
        let mut input_uses = vec![0u32; module.manifest.inputs.len()];
        let mut float_at_inputs = HashSet::new();
        collect_input_access_counts(
            &function.body,
            &types,
            &mut input_uses,
            &mut float_at_inputs,
        );
        let hoist_all = kind == FnKind::Scan || body_has_loop(&function.body);
        for (i, slot) in light_views.iter_mut().enumerate() {
            if input_uses[i] > 0 && (hoist_all || input_uses[i] >= 3) {
                let words_off = alloc_slot(8, 8);
                let changed_bits_off = alloc_slot(8, 8);
                let count_off = alloc_slot(4, 4);
                let last_elem_off = alloc_slot(4, 4);
                let element_off = alloc_slot(4, 4);
                let grid = float_at_inputs
                    .contains(&(i as u32))
                    .then(|| LightGridSlots {
                        width_off: alloc_slot(4, 4),
                        height_off: alloc_slot(4, 4),
                        last_x_off: alloc_slot(4, 4),
                        last_y_off: alloc_slot(4, 4),
                        last_z_off: alloc_slot(4, 4),
                    });
                *slot = Some(LightViewSlots {
                    words_off,
                    changed_bits_off,
                    count_off,
                    last_elem_off,
                    element_off,
                    grid,
                });
            }
        }
    }

    let mut arg_locs: Vec<Vec<(Loc, Lane)>> = Vec::new();
    let mut direct_args: HashSet<u32> = HashSet::new();
    let mut direct_arg_id: Vec<Option<u32>> = Vec::new();
    match kind {
        FnKind::Function(_) => {
            let mut arg_counts = vec![0u32; function.args.len()];
            count_arg_ops(&function.body, &mut arg_counts);
            let mut prefix_arg_id: Vec<Option<u32>> = vec![None; function.args.len()];
            for inst in &function.body {
                if let Op::Arg(idx) = inst.op {
                    let i = idx as usize;
                    if i < arg_counts.len() && arg_counts[i] == 1 {
                        prefix_arg_id[i] = Some(inst.id.0);
                    }
                } else {
                    break;
                }
            }
            direct_arg_id = vec![None; function.args.len()];
            let mut used_direct_locs: Vec<Loc> = Vec::new();
            let mut next_g = 0usize;
            let mut next_f = 0usize;
            for (arg_idx, &arg_ty) in function.args.iter().enumerate() {
                let lanes = layout::lanes(module, arg_ty);
                let mut all_in_regs = true;
                for &lane in &lanes {
                    if lane.is_float() {
                        if next_f < HELPER_ARG_XMMS.len() {
                            next_f += 1;
                        } else {
                            all_in_regs = false;
                        }
                    } else if next_g < HELPER_ARG_GPRS.len() {
                        next_g += 1;
                    } else {
                        all_in_regs = false;
                    }
                }
                if all_in_regs
                    && let Some(inst_id) = prefix_arg_id[arg_idx]
                    && !plan.aliased[inst_id as usize]
                    && plan.values[inst_id as usize].iter().all(|&(loc, _)| {
                        !matches!(loc, Loc::Const32(_)) && !used_direct_locs.contains(&loc)
                    })
                {
                    for &(loc, _) in &plan.values[inst_id as usize] {
                        used_direct_locs.push(loc);
                    }
                    direct_arg_id[arg_idx] = Some(inst_id);
                    direct_args.insert(inst_id);
                    arg_locs.push(Vec::new());
                } else {
                    let mut locs = Vec::with_capacity(lanes.len());
                    for lane in lanes {
                        let sz = lane.bytes();
                        let off = alloc_slot(sz, sz);
                        locs.push((Loc::Stack(off), lane));
                    }
                    arg_locs.push(locs);
                }
            }
        }
        FnKind::Merge => {
            for &arg_ty in &function.args {
                let lanes = layout::lanes(module, arg_ty);
                let mut locs = Vec::with_capacity(lanes.len());
                for lane in lanes {
                    let sz = lane.bytes();
                    let off = alloc_slot(sz, sz);
                    locs.push((Loc::Stack(off), lane));
                }
                arg_locs.push(locs);
            }
        }
        _ => {}
    }

    // Callee-saved GPRs: C-ABI entries save R12..R15 (reclaiming R14 when no params);
    // private helpers inherit R12..R14 untouched and only save R15 on multi-word returns.
    let mut saved_gprs: Vec<Reg> = match kind {
        FnKind::Function(fn_idx) => {
            if fn_reg_return[fn_idx] {
                Vec::new()
            } else {
                vec![Reg::R15]
            }
        }
        _ => {
            if free_r14 {
                vec![Reg::R12, Reg::R13, Reg::R15]
            } else {
                vec![Reg::R12, Reg::R13, Reg::R14, Reg::R15]
            }
        }
    };
    for &r in &plan.used_callee_gprs {
        if !saved_gprs.contains(&r) {
            saved_gprs.push(r);
        }
    }

    // Callee-saved XMMs: on Win64 preserve scratch XMM14/XMM15 + allocated XMM6..XMM13.
    let mut saved_fprs: Vec<Xmm> = Vec::new();
    if target.win64 {
        saved_fprs.extend(plan.used_callee_fprs.iter().copied());
        if !matches!(kind, FnKind::Function(_)) {
            saved_fprs.push(Xmm::XMM14);
            saved_fprs.push(Xmm::XMM15);
        }
    }

    let xmm_save_off = if !saved_fprs.is_empty() {
        alloc_slot((saved_fprs.len() * 16) as u32, 16)
    } else {
        0
    };

    let leaf_no_frame = matches!(kind, FnKind::Function(_))
        && !plan.has_calls
        && saved_gprs.is_empty()
        && saved_fprs.is_empty()
        && local_cursor == target.outgoing_arg_bytes();

    // Maintain exact 16-byte RSP alignment:
    // Entry has RSP%16 == 8; `push rbp` -> 0; `n_push` pushes -> (n_push*8)%16.
    let push_bytes = (saved_gprs.len() as u32) * 8;
    let mut sub_bytes = if leaf_no_frame {
        0
    } else {
        (local_cursor + 15) & !15
    };
    if !leaf_no_frame && !(push_bytes + sub_bytes).is_multiple_of(16) {
        sub_bytes += 8;
    }
    let total_frame = if leaf_no_frame {
        8
    } else {
        (8 + push_bytes + sub_bytes) as usize
    };
    plan.local_bytes = local_cursor;

    if !leaf_no_frame {
        emit_prologue(asm, sub_bytes, &saved_gprs, &saved_fprs, xmm_save_off);
    }

    // Pin invariants for C-ABI entry points (`Function` inherits R12..R14 from caller).
    if !matches!(kind, FnKind::Function(_)) {
        let arg0 = if target.win64 { Reg::RCX } else { Reg::RDI };
        asm.mov_rr(true, Reg::R12, arg0);
        asm.mov_rm(true, Reg::R13, Reg::R12, offsets::VIEWS);
        if !free_r14 {
            asm.mov_rm(true, Reg::R14, Reg::R12, offsets::PARAMS);
        }
    }

    let epilogue = asm.label();

    let mut constants = HashMap::new();
    collect_constants(module, &function.body, &types, &mut constants);

    let mut fx = Fx {
        target,
        module,
        safety,
        asm,
        plan,
        types,
        use_counts,
        fn_labels,
        fn_reg_return,
        fn_uses_work,
        epilogue,
        scratch_off,
        call_out_off,
        call_arg_off,
        subscript_tmp_off,
        coords: None,
        loops: Vec::new(),
        scan_state: None,
        arg_locs,
        direct_args,
        settled_views,
        light_views,
        budget,
        work_slots,
        group: group_slots,
        running_lane_off: None,
        constants,
        const_array_labels: HashMap::new(),
        cold_stubs: Vec::new(),
        rodata_tables: Vec::new(),
        jump_tables: Vec::new(),
        may_fail: false,
        elided_checks: 0,
        const_match_tables: 0,
    };

    match kind {
        FnKind::Map => {
            let (x0_off, x_off, y_off, z_off, count_off, taken_off) = map_slots.unwrap();
            fx.emit_map_entry(
                function, x0_off, x_off, y_off, z_off, count_off, taken_off, row_inv,
            );
        }
        FnKind::Scan => {
            let (idx_off, zero_off, carried_locs) = scan_slots.unwrap();
            // Signature: `(ctx, index: u32, carried_ptr: *const u32, out_ptr: *mut u32)`.
            let (idx_r, car_r, out_r) = if target.win64 {
                (Reg::RDX, Reg::R8, Reg::R9)
            } else {
                (Reg::RSI, Reg::RDX, Reg::RCX)
            };
            fx.asm.mov_rr(true, Reg::R15, out_r);
            fx.asm.mov_mr(false, Reg::RSP, idx_off, idx_r);
            fx.asm.xor_rr(false, Reg::RAX, Reg::RAX);
            fx.asm.mov_mr(false, Reg::RSP, zero_off, Reg::RAX);
            let mut src_off = 0i32;
            for &(loc, lane) in &carried_locs {
                let Loc::Stack(dst_off) = loc else {
                    unreachable!();
                };
                fx.asm.mov_rm(lane.is_wide(), Reg::RAX, car_r, src_off);
                fx.asm.mov_mr(lane.is_wide(), Reg::RSP, dst_off, Reg::RAX);
                src_off += lane.bytes() as i32;
            }
            fx.coords = Some(CoordSlots {
                x_off: idx_off,
                y_off: zero_off,
                z_off: zero_off,
            });
            fx.scan_state = Some((carried_locs, Loc::Stack(idx_off)));
            fx.load_light_views();
            fx.load_work_from_ctx();
            fx.emit_block(&function.body);
            fx.store_work_to_ctx();
            fx.store_results_to_out(&function.results, Reg::R15);
        }
        FnKind::Init => {
            // Signature: `(ctx, out_ptr: *mut u32)`.
            let out_r = if target.win64 { Reg::RDX } else { Reg::RSI };
            fx.asm.mov_rr(true, Reg::R15, out_r);
            fx.load_work_from_ctx();
            fx.emit_block(&function.body);
            fx.store_work_to_ctx();
            fx.store_results_to_out(&function.results, Reg::R15);
        }
        FnKind::Merge => {
            // Signature: `(ctx, a_ptr: *const u32, b_ptr: *const u32, out_ptr: *mut u32)`.
            let (a_r, b_r, out_r) = if target.win64 {
                (Reg::RDX, Reg::R8, Reg::R9)
            } else {
                (Reg::RSI, Reg::RDX, Reg::RCX)
            };
            fx.asm.mov_rr(true, Reg::R15, out_r);
            for (arg_idx, ptr_reg) in [a_r, b_r].into_iter().enumerate() {
                let mut src_off = 0i32;
                let locs = fx.arg_locs[arg_idx].clone();
                for (loc, lane) in locs {
                    let Loc::Stack(dst_off) = loc else {
                        unreachable!();
                    };
                    fx.asm.mov_rm(lane.is_wide(), Reg::RAX, ptr_reg, src_off);
                    fx.asm.mov_mr(lane.is_wide(), Reg::RSP, dst_off, Reg::RAX);
                    src_off += lane.bytes() as i32;
                }
            }
            fx.load_work_from_ctx();
            fx.emit_block(&function.body);
            fx.store_work_to_ctx();
            fx.store_results_to_out(&function.results, Reg::R15);
        }
        FnKind::Function(fn_idx) => {
            // Private helper ABI:
            // R12..R14 = ctx/views/params (preserved), RAX = out_ptr (if multi-word return),
            // RCX/RDX/R8/R9 = first 4 int/long lanes, XMM0..XMM5 = first 6 float/double lanes,
            // R11 = pointer to overflow arg buffer (if any).
            if !fx.fn_reg_return[fn_idx] {
                fx.asm.mov_rr(true, Reg::R15, Reg::RAX);
            }
            let mut next_gpr = 0usize;
            let mut next_fpr = 0usize;
            let mut ovf_off = 0i32;
            let mut gpr_moves: Vec<(Loc, Loc, Lane)> = Vec::new();
            let mut fpr_moves: Vec<(Loc, Loc, Lane)> = Vec::new();
            let all_args = fx.arg_locs.clone();
            for (arg_idx, _) in function.args.iter().enumerate() {
                let target_locs = if let Some(inst_id) = direct_arg_id[arg_idx] {
                    fx.plan.values[inst_id as usize].clone()
                } else {
                    all_args[arg_idx].clone()
                };
                for &(dst_loc, lane) in &target_locs {
                    if lane.is_float() {
                        if next_fpr < HELPER_ARG_XMMS.len() {
                            fpr_moves.push((dst_loc, Loc::Fpr(HELPER_ARG_XMMS[next_fpr]), lane));
                            next_fpr += 1;
                        } else {
                            let Loc::Stack(dst_off) = dst_loc else {
                                unreachable!("overflow arg uses stack arg_locs");
                            };
                            if lane.is_wide() {
                                ovf_off = (ovf_off + 7) & !7;
                                fx.asm.movsd_rm(Xmm::XMM14, Reg::R11, ovf_off);
                                fx.asm.movsd_mr(Reg::RSP, dst_off, Xmm::XMM14);
                            } else {
                                fx.asm.movss_rm(Xmm::XMM14, Reg::R11, ovf_off);
                                fx.asm.movss_mr(Reg::RSP, dst_off, Xmm::XMM14);
                            }
                            ovf_off += lane.bytes() as i32;
                        }
                    } else if next_gpr < HELPER_ARG_GPRS.len() {
                        gpr_moves.push((dst_loc, Loc::Gpr(HELPER_ARG_GPRS[next_gpr]), lane));
                        next_gpr += 1;
                    } else {
                        let Loc::Stack(dst_off) = dst_loc else {
                            unreachable!("overflow arg uses stack arg_locs");
                        };
                        if lane.is_wide() {
                            ovf_off = (ovf_off + 7) & !7;
                        }
                        fx.asm.mov_rm(lane.is_wide(), Reg::RAX, Reg::R11, ovf_off);
                        fx.asm.mov_mr(lane.is_wide(), Reg::RSP, dst_off, Reg::RAX);
                        ovf_off += lane.bytes() as i32;
                    }
                }
            }
            emit_parallel_moves(fx.asm, &gpr_moves);
            emit_parallel_moves(fx.asm, &fpr_moves);
            fx.load_light_views();
            if fx.fn_uses_work[fn_idx] {
                fx.load_work_from_ctx();
            }
            fx.emit_block(&function.body);
            if fx.fn_uses_work[fn_idx] {
                fx.store_work_to_ctx();
            }
            if fx.fn_reg_return[fn_idx] {
                let res = function.results[0];
                let (loc, lane) = fx.plan.values[res.0 as usize][0];
                if lane.is_float() {
                    load_fpr(fx.asm, Xmm::XMM0, loc, lane);
                } else {
                    load_gpr(fx.asm, Reg::RAX, loc, lane);
                }
            } else {
                fx.store_results_to_out(&function.results, Reg::R15);
            }
        }
    }

    // Epilogue & Out-of-Line Cold Stubs + Rodata / Jump Tables.
    fx.asm.bind(fx.epilogue);
    if leaf_no_frame {
        fx.asm.ret();
    } else {
        emit_epilogue(fx.asm, sub_bytes, &saved_gprs, &saved_fprs, xmm_save_off);
    }

    let stubs = std::mem::take(&mut fx.cold_stubs);
    for (stub_lbl, ret_lbl, code) in stubs {
        fx.asm.bind(stub_lbl);
        fx.asm.mov_rm(false, Reg::R11, Reg::R12, offsets::ERROR);
        fx.asm.test_rr(false, Reg::R11, Reg::R11);
        fx.asm.jcc(Cc::Ne, ret_lbl);
        fx.asm.mov_imm32(Reg::R11, code);
        fx.asm.mov_mr(false, Reg::R12, offsets::ERROR, Reg::R11);
        fx.asm.jmp(ret_lbl);
    }

    let tables = std::mem::take(&mut fx.rodata_tables);
    for (lbl, words) in tables {
        fx.asm.align_zero(8);
        fx.asm.bind(lbl);
        for w in words {
            fx.asm.emit_u32(w);
        }
    }

    let jts = std::mem::take(&mut fx.jump_tables);
    for (jt_lbl, targets) in jts {
        fx.asm.align_zero(4);
        fx.asm.bind(jt_lbl);
        for target in targets {
            fx.asm.emit_rel32(jt_lbl, target);
        }
    }

    let mut clobbered = fx.plan.clobbered;
    if !leaf_no_frame && sub_bytes / 4096 > 4 {
        clobbered.gprs |= 1u32 << Reg::R10.0;
    }
    Ok(FnStats {
        frame_bytes: total_frame,
        elided_checks: fx.elided_checks,
        const_match_tables: fx.const_match_tables,
        clobbered,
    })
}

fn emit_prologue(
    asm: &mut Asm,
    sub_bytes: u32,
    saved_gprs: &[Reg],
    saved_fprs: &[Xmm],
    xmm_save_off: i32,
) {
    asm.push(Reg::RBP);
    asm.mov_rr(true, Reg::RBP, Reg::RSP);
    for &r in saved_gprs {
        asm.push(r);
    }
    if sub_bytes > 0 {
        if sub_bytes <= 4096 {
            asm.sub_ri(true, Reg::RSP, sub_bytes as i32);
        } else {
            // Inline 4 KiB page-touching stack probe (satisfies Win64 guard pages without `__chkstk`).
            let pages = sub_bytes / 4096;
            let rem = sub_bytes % 4096;
            if pages <= 4 {
                for _ in 0..pages {
                    asm.sub_ri(true, Reg::RSP, 4096);
                    asm.mov_mr(false, Reg::RSP, 0, Reg::RAX);
                }
            } else {
                asm.mov_imm32(Reg::R10, pages);
                let probe = asm.label();
                asm.bind(probe);
                asm.sub_ri(true, Reg::RSP, 4096);
                asm.mov_mr(false, Reg::RSP, 0, Reg::RAX);
                asm.sub_ri(false, Reg::R10, 1);
                asm.jcc(Cc::Ne, probe);
            }
            if rem > 0 {
                asm.sub_ri(true, Reg::RSP, rem as i32);
            }
        }
    }
    for (i, &xr) in saved_fprs.iter().enumerate() {
        asm.movdqu_mr(Reg::RSP, xmm_save_off + (i as i32) * 16, xr);
    }
}

fn emit_epilogue(
    asm: &mut Asm,
    sub_bytes: u32,
    saved_gprs: &[Reg],
    saved_fprs: &[Xmm],
    xmm_save_off: i32,
) {
    for (i, &xr) in saved_fprs.iter().enumerate() {
        asm.movdqu_rm(xr, Reg::RSP, xmm_save_off + (i as i32) * 16);
    }
    if sub_bytes > 0 {
        asm.add_ri(true, Reg::RSP, sub_bytes as i32);
    }
    for &r in saved_gprs.iter().rev() {
        asm.pop(r);
    }
    asm.pop(Reg::RBP);
    asm.ret();
}

impl Fx<'_> {
    /// Emits `Kind::Map` / `Mode::Group` entry loop:
    /// `(ctx, x0: u32, y: u32, z: u32, count: u32, out0: *mut u32)`.
    #[allow(clippy::too_many_arguments)]
    fn emit_map_entry(
        &mut self,
        function: &Function,
        x0_off: i32,
        x_off: i32,
        y_off: i32,
        z_off: i32,
        count_off: i32,
        taken_off: i32,
        row_inv: Option<&RowInvariantPlan>,
    ) {
        if self.target.win64 {
            // RCX=ctx (already in R12), EDX=x0, R8D=y, R9D=z, [RBP+48]=count, [RBP+56]=out0.
            self.asm.mov_rm(false, Reg::RAX, Reg::RBP, 48); // count
            self.asm.test_rr(false, Reg::RAX, Reg::RAX);
            self.asm.jcc(Cc::E, self.epilogue);
            self.asm.mov_mr(false, Reg::RSP, count_off, Reg::RAX);
            self.asm.mov_rm(true, Reg::R15, Reg::RBP, 56); // out0
            self.asm.mov_mr(false, Reg::RSP, x0_off, Reg::RDX);
            self.asm.mov_mr(false, Reg::RSP, y_off, Reg::R8);
            self.asm.mov_mr(false, Reg::RSP, z_off, Reg::R9);
        } else {
            // RDI=ctx (already in R12), ESI=x0, EDX=y, ECX=z, R8D=count, R9=out0.
            self.asm.test_rr(false, Reg::R8, Reg::R8);
            self.asm.jcc(Cc::E, self.epilogue);
            self.asm.mov_rr(true, Reg::R15, Reg::R9);
            self.asm.mov_mr(false, Reg::RSP, x0_off, Reg::RSI);
            self.asm.mov_mr(false, Reg::RSP, y_off, Reg::RDX);
            self.asm.mov_mr(false, Reg::RSP, z_off, Reg::RCX);
            self.asm.mov_mr(false, Reg::RSP, count_off, Reg::R8);
        }
        self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
        self.asm.mov_mr(false, Reg::RSP, taken_off, Reg::RAX);

        let is_group = self.group.is_some();
        if is_group || self.work_slots.is_some() {
            self.may_fail = true;
        }

        if !is_group {
            self.settle_map_views(x0_off, y_off, z_off);
        }

        self.coords = Some(CoordSlots {
            x_off,
            y_off,
            z_off,
        });

        // Row-invariant LICM preamble: evaluate y/z/param/state-only ops ONCE per scanline!
        if !is_group && let Some(ri) = row_inv {
            for inst in &function.body {
                if !ri.hoisted.contains(&inst.id.0) {
                    continue;
                }
                if let Some(&(axis, is_int)) = ri.coord_yz.get(&inst.id.0) {
                    let (d_loc, d_lane) = self.plan.values[inst.id.0 as usize][0];
                    let src_off = if axis == 1 { y_off } else { z_off };
                    self.asm.mov_rm(false, Reg::RAX, Reg::RSP, src_off);
                    if is_int {
                        store_gpr(self.asm, d_loc, Reg::RAX, d_lane);
                    } else {
                        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                        self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                        regalloc::store_fpr(self.asm, d_loc, Xmm::XMM14, d_lane);
                    }
                } else {
                    self.emit_inst(inst);
                }
            }
        }

        let loop_hdr = self.asm.label();
        self.asm.bind(loop_hdr);

        // x = x0 + taken
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, x0_off);
        self.asm.mov_rm(false, Reg::RCX, Reg::RSP, taken_off);
        self.asm.add_rr(false, Reg::RAX, Reg::RCX);
        self.asm.mov_mr(false, Reg::RSP, x_off, Reg::RAX);

        if self.budget.is_some() {
            self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
            self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
            self.set_work_count_from(Reg::RAX, Reg::RCX);
        }

        if let Some(group) = self.group {
            self.emit_open_lanes(group);
        }

        if !is_group && let Some(ri) = row_inv {
            for inst in &function.body {
                if !ri.hoisted.contains(&inst.id.0) {
                    self.emit_inst(inst);
                }
            }
        } else {
            self.emit_block(&function.body);
        }

        let out_bytes = self.store_results_to_out(&function.results, Reg::R15);

        if let Some(group) = self.group {
            self.emit_settle_lanes(group);
        } else if let Some((count_slot, _, _)) = self.work_slots {
            self.asm.mov_rm(false, Reg::RAX, Reg::RSP, count_slot);
            self.asm
                .and_ri(false, Reg::RAX, (entelechy_ir::WORK_BLOCK - 1) as i32);
            self.asm.mov_rm(true, Reg::RCX, Reg::R12, offsets::LEFT);
            self.asm.add_rr(true, Reg::RCX, Reg::RAX);
            self.asm.mov_mr(true, Reg::R12, offsets::LEFT, Reg::RCX);
        }

        if self.may_fail {
            let ok_lbl = self.asm.label();
            self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::ERROR);
            self.asm.test_rr(false, Reg::RAX, Reg::RAX);
            self.asm.jcc(Cc::E, ok_lbl);
            if !is_group {
                self.asm.mov_rm(false, Reg::RCX, Reg::RSP, x_off);
                self.asm
                    .mov_mr(false, Reg::R12, offsets::ERROR_AT, Reg::RCX);
            }
            self.asm.jmp(self.epilogue);
            self.asm.bind(ok_lbl);
        }

        if out_bytes > 0 {
            self.asm.add_ri(true, Reg::R15, out_bytes);
        }
        for v in self.settled_views.iter().flatten() {
            if !v.needs_sample {
                continue;
            }
            self.asm.mov_rm(true, Reg::RAX, Reg::RSP, v.at_off);
            self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.element_off);
            self.asm.add_rr(true, Reg::RAX, Reg::RCX);
            self.asm.mov_rm(true, Reg::RDX, Reg::RSP, v.end_off);
            self.asm.cmp_rr(true, Reg::RAX, Reg::RDX);
            self.asm.cmov(true, Cc::A, Reg::RAX, Reg::RDX);
            self.asm.mov_mr(true, Reg::RSP, v.at_off, Reg::RAX);
        }
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, taken_off);
        self.asm.add_ri(false, Reg::RAX, 1);
        self.asm.mov_mr(false, Reg::RSP, taken_off, Reg::RAX);
        self.asm.mov_rm(false, Reg::RCX, Reg::RSP, count_off);
        self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
        self.asm.jcc(Cc::B, loop_hdr);
    }

    fn settle_map_views(&mut self, x0_off: i32, y_off: i32, z_off: i32) {
        let views = self.settled_views.clone();
        for (input, slot) in views.iter().enumerate() {
            let Some(v) = slot else { continue };
            self.load_view_ptr(Reg::R11, input as u32);
            self.asm
                .mov_rm(true, Reg::RAX, Reg::R11, offsets::VIEW_WORDS);
            self.asm.mov_mr(true, Reg::RSP, v.words_off, Reg::RAX);
            self.asm
                .mov_rm(false, Reg::RAX, Reg::R11, offsets::VIEW_BYTES);
            self.asm.mov_mr(false, Reg::RSP, v.element_off, Reg::RAX);
            self.asm
                .mov_rm(false, Reg::RAX, Reg::R11, offsets::VIEW_COUNT);
            self.asm.mov_mr(false, Reg::RSP, v.count_off, Reg::RAX);
            self.asm.sub_ri(false, Reg::RAX, 1);
            self.asm.mov_mr(false, Reg::RSP, v.last_elem_off, Reg::RAX);

            self.asm
                .mov_rm(false, Reg::RAX, Reg::R11, offsets::VIEW_WIDTH);
            self.asm.mov_mr(false, Reg::RSP, v.width_off, Reg::RAX);
            self.asm.sub_ri(false, Reg::RAX, 1);
            self.asm.mov_mr(false, Reg::RSP, v.last_x_off, Reg::RAX);

            self.asm
                .mov_rm(false, Reg::RCX, Reg::R11, offsets::VIEW_HEIGHT);
            self.asm.mov_mr(false, Reg::RSP, v.height_off, Reg::RCX);
            self.asm.sub_ri(false, Reg::RCX, 1);
            self.asm.mov_mr(false, Reg::RSP, v.last_y_off, Reg::RCX);

            self.asm
                .mov_rm(false, Reg::RDX, Reg::R11, offsets::VIEW_DEPTH);
            self.asm.sub_ri(false, Reg::RDX, 1);
            self.asm.mov_mr(false, Reg::RSP, v.last_z_off, Reg::RDX);

            if v.needs_sample {
                // cz = umin(z, last_z)
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, z_off);
                self.asm.cmp_rr(false, Reg::RAX, Reg::RDX);
                self.asm.cmov(false, Cc::A, Reg::RAX, Reg::RDX);
                // row = (cz * height + umin(y, last_y)) * width
                self.asm.mov_rm(false, Reg::RDX, Reg::RSP, v.height_off);
                self.asm.imul_rr(false, Reg::RAX, Reg::RDX);
                self.asm.mov_rm(false, Reg::RDX, Reg::RSP, y_off);
                self.asm.cmp_rr(false, Reg::RDX, Reg::RCX);
                self.asm.cmov(false, Cc::A, Reg::RDX, Reg::RCX);
                self.asm.add_rr(false, Reg::RAX, Reg::RDX);
                self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.width_off);
                self.asm.imul_rr(false, Reg::RAX, Reg::RCX); // EAX = row

                // end_ptr = words + u64(row + last_x) * element_bytes
                self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.last_x_off);
                self.asm.mov_rr(false, Reg::RDX, Reg::RAX);
                self.asm.add_rr(false, Reg::RDX, Reg::RCX);
                self.asm.mov_rm(false, Reg::R11, Reg::RSP, v.element_off);
                self.asm.imul_rr(true, Reg::RDX, Reg::R11);
                self.asm.mov_rm(true, Reg::R11, Reg::RSP, v.words_off);
                self.asm.add_rr(true, Reg::RDX, Reg::R11);
                self.asm.mov_mr(true, Reg::RSP, v.end_off, Reg::RDX);

                // at_ptr = words + u64(row + umin(x0, last_x)) * element_bytes
                self.asm.mov_rm(false, Reg::RDX, Reg::RSP, x0_off);
                self.asm.cmp_rr(false, Reg::RDX, Reg::RCX);
                self.asm.cmov(false, Cc::A, Reg::RDX, Reg::RCX);
                self.asm.add_rr(false, Reg::RAX, Reg::RDX);
                self.asm.mov_rm(false, Reg::RCX, Reg::RSP, v.element_off);
                self.asm.imul_rr(true, Reg::RAX, Reg::RCX);
                self.asm.add_rr(true, Reg::RAX, Reg::R11);
                self.asm.mov_mr(true, Reg::RSP, v.at_off, Reg::RAX);
            }
        }
    }

    fn load_light_views(&mut self) {
        let views = self.light_views.clone();
        for (input, slot) in views.iter().enumerate() {
            let Some(v) = slot else { continue };
            self.load_view_ptr(Reg::R11, input as u32);
            self.asm
                .mov_rm(true, Reg::RAX, Reg::R11, offsets::VIEW_WORDS);
            self.asm.mov_mr(true, Reg::RSP, v.words_off, Reg::RAX);
            self.asm
                .mov_rm(true, Reg::RAX, Reg::R11, offsets::VIEW_CHANGED_BITS);
            self.asm
                .mov_mr(true, Reg::RSP, v.changed_bits_off, Reg::RAX);
            self.asm
                .mov_rm(false, Reg::RAX, Reg::R11, offsets::VIEW_COUNT);
            self.asm.mov_mr(false, Reg::RSP, v.count_off, Reg::RAX);
            self.asm.sub_ri(false, Reg::RAX, 1);
            self.asm.mov_mr(false, Reg::RSP, v.last_elem_off, Reg::RAX);
            self.asm
                .mov_rm(false, Reg::RAX, Reg::R11, offsets::VIEW_BYTES);
            self.asm.mov_mr(false, Reg::RSP, v.element_off, Reg::RAX);
            if let Some(g) = v.grid {
                self.asm
                    .mov_rm(false, Reg::RAX, Reg::R11, offsets::VIEW_WIDTH);
                self.asm.mov_mr(false, Reg::RSP, g.width_off, Reg::RAX);
                self.asm.sub_ri(false, Reg::RAX, 1);
                self.asm.mov_mr(false, Reg::RSP, g.last_x_off, Reg::RAX);
                self.asm
                    .mov_rm(false, Reg::RAX, Reg::R11, offsets::VIEW_HEIGHT);
                self.asm.mov_mr(false, Reg::RSP, g.height_off, Reg::RAX);
                self.asm.sub_ri(false, Reg::RAX, 1);
                self.asm.mov_mr(false, Reg::RSP, g.last_y_off, Reg::RAX);
                self.asm
                    .mov_rm(false, Reg::RAX, Reg::R11, offsets::VIEW_DEPTH);
                self.asm.sub_ri(false, Reg::RAX, 1);
                self.asm.mov_mr(false, Reg::RSP, g.last_z_off, Reg::RAX);
            }
        }
    }

    pub(crate) fn store_results_to_out(
        &mut self,
        results: &[entelechy_ir::ValueId],
        out_reg: Reg,
    ) -> i32 {
        let mut off = 0i32;
        for res in results {
            let locs = self.plan.values[res.0 as usize].clone();
            for (loc, lane) in locs {
                if lane.is_float() {
                    load_fpr(self.asm, Xmm::XMM14, loc, lane);
                    if lane.is_wide() {
                        self.asm.movsd_mr(out_reg, off, Xmm::XMM14);
                    } else {
                        self.asm.movss_mr(out_reg, off, Xmm::XMM14);
                    }
                } else {
                    load_gpr(self.asm, Reg::RAX, loc, lane);
                    self.asm.mov_mr(lane.is_wide(), out_reg, off, Reg::RAX);
                }
                off += lane.bytes() as i32;
            }
        }
        off
    }

    // -------------------------------------------------------------------------
    // Work Budget Accounting
    // -------------------------------------------------------------------------

    pub(crate) fn set_work_count_from(&mut self, work_reg: Reg, seen_reg: Reg) {
        let (Some(budget), Some((count_off, next_off, seen_off))) = (self.budget, self.work_slots)
        else {
            return;
        };
        self.asm.mov_mr(false, Reg::RSP, count_off, work_reg);
        self.asm.mov_mr(false, Reg::RSP, seen_off, seen_reg);
        // block_end = (seen | (WORK_BLOCK - 1)) + 1
        self.asm.mov_rr(false, Reg::RDX, seen_reg);
        self.asm
            .or_ri(false, Reg::RDX, (entelechy_ir::WORK_BLOCK - 1) as i32);
        self.asm.add_ri(false, Reg::RDX, 1);
        self.asm.mov_imm32(Reg::R11, budget.wrapping_add(1));
        self.asm.cmp_rr(false, Reg::RDX, Reg::R11);
        self.asm.cmov(false, Cc::A, Reg::RDX, Reg::R11);
        self.asm.mov_mr(false, Reg::RSP, next_off, Reg::RDX);
    }

    pub(crate) fn load_work_from_ctx(&mut self) {
        if self.work_slots.is_none() {
            return;
        }
        self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::WORK);
        self.asm.mov_rm(false, Reg::RCX, Reg::R12, offsets::LOOKED);
        self.set_work_count_from(Reg::RAX, Reg::RCX);
    }

    pub(crate) fn store_work_to_ctx(&mut self) {
        let Some((count_off, _, seen_off)) = self.work_slots else {
            return;
        };
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, count_off);
        self.asm.mov_rm(false, Reg::RCX, Reg::RSP, seen_off);
        self.asm.mov_mr(false, Reg::R12, offsets::WORK, Reg::RAX);
        self.asm.mov_mr(false, Reg::R12, offsets::LOOKED, Reg::RCX);
    }

    pub(crate) fn emit_fail_if_cond(&mut self, cc: Cc, code: u32) {
        self.may_fail = true;
        let stub = self.asm.label();
        let ret = self.asm.label();
        self.asm.jcc(cc, stub);
        self.asm.bind(ret);
        self.cold_stubs.push((stub, ret, code));
    }

    pub(crate) fn emit_record_failure_inline(&mut self, code: u32) {
        self.may_fail = true;
        let already = self.asm.label();
        self.asm.mov_rm(false, Reg::R11, Reg::R12, offsets::ERROR);
        self.asm.test_rr(false, Reg::R11, Reg::R11);
        self.asm.jcc(Cc::Ne, already);
        self.asm.mov_imm32(Reg::R11, code);
        self.asm.mov_mr(false, Reg::R12, offsets::ERROR, Reg::R11);
        self.asm.bind(already);
    }

    /// Computes linear element index into `dst` (clobbers `RAX`, `RCX`, `RDX`).
    pub(crate) fn emit_element_index(&mut self, dst: Reg) {
        let c = self.coords.expect("element() requires coordinates");
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, c.z_off);
        self.asm.mov_rm(false, Reg::RCX, Reg::R12, offsets::HEIGHT);
        self.asm.imul_rr(false, Reg::RAX, Reg::RCX);
        self.asm.mov_rm(false, Reg::RCX, Reg::RSP, c.y_off);
        self.asm.add_rr(false, Reg::RAX, Reg::RCX);
        self.asm.mov_rm(false, Reg::RCX, Reg::R12, offsets::WIDTH);
        self.asm.imul_rr(false, Reg::RAX, Reg::RCX);
        self.asm.mov_rm(false, Reg::RCX, Reg::RSP, c.x_off);
        self.asm.add_rr(false, Reg::RAX, Reg::RCX);
        if dst != Reg::RAX {
            self.asm.mov_rr(false, dst, Reg::RAX);
        }
    }

    // -------------------------------------------------------------------------
    // Mode::Group Lane Helpers
    // -------------------------------------------------------------------------

    fn emit_open_lanes(&mut self, g: GroupSlots) {
        self.emit_element_index(Reg::RAX);
        self.asm.mov_mr(false, Reg::RSP, g.first_off, Reg::RAX);
        self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
        self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
        let init_loop = self.asm.label();
        self.asm.bind(init_loop);
        self.asm
            .mov_mr_sib(false, Reg::RSP, Reg::RCX, 2, g.work_off, Reg::RAX);
        self.asm
            .mov_mr_sib(false, Reg::RSP, Reg::RCX, 2, g.seen_off, Reg::RAX);
        self.asm
            .mov_mr_sib(false, Reg::RSP, Reg::RCX, 2, g.failed_off, Reg::RAX);
        self.asm.add_ri(false, Reg::RCX, 1);
        self.asm.cmp_ri(false, Reg::RCX, g.size as i32);
        self.asm.jcc(Cc::B, init_loop);

        self.asm.mov_imm32(Reg::RAX, g.size);
        self.asm.mov_mr(false, Reg::RSP, g.held_off, Reg::RAX);
    }

    fn emit_settle_lanes(&mut self, g: GroupSlots) {
        if self.work_slots.is_none() {
            return;
        }
        self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
        let settle_loop = self.asm.label();
        self.asm.bind(settle_loop);
        self.asm
            .mov_rm_sib(false, Reg::RAX, Reg::RSP, Reg::RCX, 2, g.work_off);
        self.asm
            .and_ri(false, Reg::RAX, (entelechy_ir::WORK_BLOCK - 1) as i32);
        self.asm.mov_rm(true, Reg::RDX, Reg::R12, offsets::LEFT);
        self.asm.add_rr(true, Reg::RDX, Reg::RAX);
        self.asm.mov_mr(true, Reg::R12, offsets::LEFT, Reg::RDX);
        self.asm.add_ri(false, Reg::RCX, 1);
        self.asm.cmp_ri(false, Reg::RCX, g.size as i32);
        self.asm.jcc(Cc::B, settle_loop);
    }

    // -------------------------------------------------------------------------
    // Block & Instruction Lowering
    // -------------------------------------------------------------------------

    pub(crate) fn emit_block(&mut self, body: &[Instruction]) {
        let mut i = 0;
        while i < body.len() {
            // Pattern A: `bitand = x & mask; cmp = (bitand == 0 | bitand != 0); if cmp { ... }`
            // Fuses directly into 1-instruction `TEST` + `Jcc` (or `CMOV`/`SETcc`)!
            if i + 2 < body.len()
                && let Op::Binary(entelechy_ir::BinaryOp::BitAnd, bx, bm) = body[i].op
                && self.use_counts[body[i].id.0 as usize] == 1
                && self.plan.values[body[i].id.0 as usize].len() == 1
                && self.use_counts[body[i + 1].id.0 as usize] == 1
                && ops::is_fusable_cond(self, &body[i + 1])
                && let Op::If {
                    condition,
                    then,
                    otherwise,
                } = &body[i + 2].op
                && *condition == body[i + 1].id
            {
                let if_inst = &body[i + 2];
                let dst_locs = self.plan.values[if_inst.id.0 as usize].clone();
                let is_select = dst_locs.len() <= 4
                    && scalar_if_is_select_safe(
                        self.module,
                        &then.body,
                        &otherwise.body,
                        &self.types,
                        self.target.features.fma,
                    );
                let select_ok = is_select
                    && then.body.is_empty()
                    && otherwise.body.is_empty()
                    && dst_locs.len() == 1
                    && !dst_locs[0].1.is_float();
                if (!is_select || select_ok)
                    && let Op::Binary(
                        entelechy_ir::BinaryOp::Equal | entelechy_ir::BinaryOp::NotEqual,
                        ca,
                        cb,
                    ) = body[i + 1].op
                    && ((ca == body[i].id
                        && self.plan.values[cb.0 as usize][0].0 == Loc::Const32(0))
                        || (cb == body[i].id
                            && self.plan.values[ca.0 as usize][0].0 == Loc::Const32(0)))
                {
                    self.record_constant(if_inst);
                    let cc =
                        ops::emit_compare_flags(self, &body[i + 1], Some((body[i].id, bx, bm)));
                    self.emit_if_with_flags(cc, select_ok, then, otherwise, &dst_locs);
                    i += 3;
                    continue;
                }
            }

            // Pattern B: `cmp = (a < b | a == b | !x | ...); if cmp { ... }`
            // Eliminates `SETcc` + `MOVZX` + `TEST` and branches/selects directly on `EFLAGS`!
            if i + 1 < body.len()
                && self.use_counts[body[i].id.0 as usize] == 1
                && ops::is_fusable_cond(self, &body[i])
                && let Op::If {
                    condition,
                    then,
                    otherwise,
                } = &body[i + 1].op
                && *condition == body[i].id
            {
                let if_inst = &body[i + 1];
                let dst_locs = self.plan.values[if_inst.id.0 as usize].clone();
                let is_select = dst_locs.len() <= 4
                    && scalar_if_is_select_safe(
                        self.module,
                        &then.body,
                        &otherwise.body,
                        &self.types,
                        self.target.features.fma,
                    );
                let select_ok = is_select
                    && then.body.is_empty()
                    && otherwise.body.is_empty()
                    && dst_locs.len() == 1
                    && !dst_locs[0].1.is_float();
                if !is_select || select_ok {
                    self.record_constant(if_inst);
                    let cc = ops::emit_compare_flags(self, &body[i], None);
                    self.emit_if_with_flags(cc, select_ok, then, otherwise, &dst_locs);
                    i += 2;
                    continue;
                }
            }

            self.record_constant(&body[i]);
            self.emit_inst(&body[i]);
            i += 1;
        }
    }

    fn emit_if_with_flags(
        &mut self,
        true_cc: Cc,
        is_select: bool,
        then: &entelechy_ir::Block,
        otherwise: &entelechy_ir::Block,
        dst_locs: &[(Loc, Lane)],
    ) {
        if is_select {
            debug_assert!(then.body.is_empty() && otherwise.body.is_empty() && dst_locs.len() == 1);
            let (d, lane) = dst_locs[0];
            let t_loc = self.plan.values[then.result.0 as usize][0].0;
            let e_loc = self.plan.values[otherwise.result.0 as usize][0].0;
            let rd = regalloc::dst_gpr(d, Reg::RAX);
            match (t_loc, e_loc) {
                (Loc::Const32(1), Loc::Const32(0)) if !lane.is_wide() => {
                    self.asm.setcc(true_cc, rd);
                    self.asm.movzx_8(rd, rd);
                    regalloc::commit_gpr(self.asm, d, rd, lane);
                }
                (Loc::Const32(0), Loc::Const32(1)) if !lane.is_wide() => {
                    self.asm.setcc(true_cc.invert(), rd);
                    self.asm.movzx_8(rd, rd);
                    regalloc::commit_gpr(self.asm, d, rd, lane);
                }
                _ => {
                    // Load `e_loc` into `RAX` and `t_loc` into `RCX` without clobbering `EFLAGS`!
                    let load_keep_flags = |asm: &mut Asm, dst: Reg, loc: Loc, lane: Lane| match loc
                    {
                        Loc::Gpr(src) => {
                            if dst != src || !lane.is_wide() {
                                asm.mov_rr(lane.is_wide(), dst, src);
                            }
                        }
                        Loc::Stack(off) => asm.mov_rm(lane.is_wide(), dst, Reg::RSP, off),
                        Loc::Const32(bits) => asm.mov_imm32_keep_flags(dst, bits),
                        Loc::Fpr(x) => {
                            if lane.is_wide() {
                                asm.movq_r_xmm(dst, x);
                            } else {
                                asm.movd_r_xmm(dst, x);
                            }
                        }
                    };
                    load_keep_flags(self.asm, Reg::RAX, e_loc, lane);
                    let rt = match t_loc {
                        Loc::Gpr(r) if r != Reg::RAX => r,
                        _ => {
                            load_keep_flags(self.asm, Reg::RCX, t_loc, lane);
                            Reg::RCX
                        }
                    };
                    self.asm.cmov(lane.is_wide(), true_cc, Reg::RAX, rt);
                    store_gpr(self.asm, d, Reg::RAX, lane);
                }
            }
            return;
        }
        let else_lbl = self.asm.label();
        let join_lbl = self.asm.label();
        self.asm.jcc(true_cc.invert(), else_lbl);

        self.emit_block(&then.body);
        let then_res = self.plan.values[then.result.0 as usize].clone();
        let moves: Vec<_> = dst_locs
            .iter()
            .zip(&then_res)
            .map(|(&(d, lane), &(s, _))| (d, s, lane))
            .collect();
        emit_parallel_moves(self.asm, &moves);
        self.asm.jmp(join_lbl);

        self.asm.bind(else_lbl);
        self.emit_block(&otherwise.body);
        let else_res = self.plan.values[otherwise.result.0 as usize].clone();
        let moves: Vec<_> = dst_locs
            .iter()
            .zip(&else_res)
            .map(|(&(d, lane), &(s, _))| (d, s, lane))
            .collect();
        emit_parallel_moves(self.asm, &moves);

        self.asm.bind(join_lbl);
    }

    fn record_constant(&mut self, inst: &Instruction) {
        if holds_wide(self.module, inst.ty) {
            return;
        }
        let words = match &inst.op {
            Op::Const(value) => Some(value.words()),
            Op::Construct(parts) => {
                let float_vec = inst.ty.components().is_some();
                let mut out = Vec::new();
                let mut ok = true;
                for part in parts {
                    let Some(pw) = self.constants.get(&part.0) else {
                        ok = false;
                        break;
                    };
                    if float_vec {
                        match self.types[part.0 as usize] {
                            Type::Float => out.extend_from_slice(pw),
                            Type::Int | Type::Bool => {
                                out.push(((pw[0] as i32) as f32).to_bits());
                            }
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    } else {
                        out.extend_from_slice(pw);
                    }
                }
                ok.then_some(out)
            }
            Op::Extract(source, component) => self.constants.get(&source.0).and_then(|sw| {
                let (start, n) = match self.types[source.0 as usize] {
                    Type::Struct(index) => (
                        field_offset(self.module, index, *component as usize),
                        layout::lanes(self.module, inst.ty).len(),
                    ),
                    other if other.order().is_some() => {
                        let n = usize::from(other.order().unwrap_or(1));
                        (*component as usize * n, n)
                    }
                    _ => (*component as usize, 1),
                };
                sw.get(start..start + n).map(|s| s.to_vec())
            }),
            _ => None,
        };
        if let Some(w) = words {
            self.constants.insert(inst.id.0, w);
        }
    }

    fn emit_inst(&mut self, inst: &Instruction) {
        let id = inst.id;
        let ty = inst.ty;
        let dst_locs = self.plan.values[id.0 as usize].clone();

        match &inst.op {
            Op::Const(value) => {
                if dst_locs.iter().all(|(l, _)| matches!(l, Loc::Const32(_))) {
                    return;
                }
                let raw = value.words();
                let mut wi = 0usize;
                for &(loc, lane) in &dst_locs {
                    match lane {
                        Lane::I32 => {
                            self.asm.mov_imm32(Reg::RAX, raw[wi]);
                            store_gpr(self.asm, loc, Reg::RAX, lane);
                            wi += 1;
                        }
                        Lane::I64 => {
                            let v = u64::from(raw[wi]) | (u64::from(raw[wi + 1]) << 32);
                            self.asm.mov_imm64(Reg::RAX, v);
                            store_gpr(self.asm, loc, Reg::RAX, lane);
                            wi += 2;
                        }
                        Lane::F32 => {
                            if raw[wi] == 0 {
                                self.asm.pxor(Xmm::XMM14, Xmm::XMM14);
                            } else {
                                self.asm.mov_imm32(Reg::R11, raw[wi]);
                                self.asm.movd_xmm_r(Xmm::XMM14, Reg::R11);
                            }
                            regalloc::store_fpr(self.asm, loc, Xmm::XMM14, lane);
                            wi += 1;
                        }
                        Lane::F64 => {
                            let v = u64::from(raw[wi]) | (u64::from(raw[wi + 1]) << 32);
                            if v == 0 {
                                self.asm.pxor(Xmm::XMM14, Xmm::XMM14);
                            } else {
                                self.asm.mov_imm64(Reg::R11, v);
                                self.asm.movq_xmm_r(Xmm::XMM14, Reg::R11);
                            }
                            regalloc::store_fpr(self.asm, loc, Xmm::XMM14, lane);
                            wi += 2;
                        }
                    }
                }
            }

            Op::Param(index) => {
                let mut byte_off = 0i32;
                for p in &self.module.manifest.params[..*index as usize] {
                    byte_off += (entelechy_ir::words(&self.module.structs, p.ty) * 4) as i32;
                }
                let mut cur = byte_off;
                for &(loc, lane) in &dst_locs {
                    if lane.is_float() {
                        if lane.is_wide() {
                            self.asm.movsd_rm(Xmm::XMM14, Reg::R14, cur);
                        } else {
                            self.asm.movss_rm(Xmm::XMM14, Reg::R14, cur);
                        }
                        regalloc::store_fpr(self.asm, loc, Xmm::XMM14, lane);
                    } else {
                        self.asm.mov_rm(lane.is_wide(), Reg::RAX, Reg::R14, cur);
                        store_gpr(self.asm, loc, Reg::RAX, lane);
                    }
                    cur += lane.bytes() as i32;
                }
            }

            Op::Arg(index) => {
                if self.direct_args.contains(&id.0) {
                    return;
                }
                let src = self.arg_locs[*index as usize].clone();
                let moves: Vec<_> = dst_locs
                    .iter()
                    .zip(&src)
                    .map(|(&(d, lane), &(s, _))| (d, s, lane))
                    .collect();
                emit_parallel_moves(self.asm, &moves);
            }

            Op::Unary(op, a) => ops::emit_unary(self, id, *op, *a, &dst_locs),
            Op::Binary(op, a, b) => ops::emit_binary(self, id, *op, *a, *b, &dst_locs),
            Op::Intrinsic(intrinsic, args) => {
                ops::emit_intrinsic(self, *intrinsic, args, &dst_locs)
            }

            Op::Construct(parts) => {
                if self.plan.aliased[id.0 as usize] {
                    return;
                }
                if ty.components().is_none() {
                    let mut moves = Vec::with_capacity(dst_locs.len());
                    let mut k = 0;
                    for part in parts {
                        for &(s, lane) in &self.plan.values[part.0 as usize] {
                            moves.push((dst_locs[k].0, s, lane));
                            k += 1;
                        }
                    }
                    emit_parallel_moves(self.asm, &moves);
                } else {
                    for (k, part) in parts.iter().enumerate() {
                        let (s, s_lane) = self.plan.values[part.0 as usize][0];
                        let (d, d_lane) = dst_locs[k];
                        match self.types[part.0 as usize] {
                            Type::Int | Type::Bool => {
                                load_gpr(self.asm, Reg::RAX, s, s_lane);
                                self.asm.cvtsi2ss(false, Xmm::XMM14, Reg::RAX);
                                regalloc::store_fpr(self.asm, d, Xmm::XMM14, d_lane);
                            }
                            _ => {
                                emit_parallel_moves(self.asm, &[(d, s, d_lane)]);
                            }
                        }
                    }
                }
            }

            Op::Extract(source, component) => {
                if self.plan.aliased[id.0 as usize] {
                    return;
                }
                let src = &self.plan.values[source.0 as usize];
                let (start, n) = match self.types[source.0 as usize] {
                    Type::Struct(index) => (
                        field_offset(self.module, index, *component as usize),
                        dst_locs.len(),
                    ),
                    other if other.order().is_some() => {
                        let n = usize::from(other.order().unwrap_or(1));
                        (*component as usize * n, n)
                    }
                    _ => (*component as usize, 1),
                };
                let moves: Vec<_> = dst_locs
                    .iter()
                    .zip(&src[start..start + n])
                    .map(|(&(d, lane), &(s, _))| (d, s, lane))
                    .collect();
                emit_parallel_moves(self.asm, &moves);
            }

            Op::Subscript(array, index) => {
                self.emit_subscript(id, ty, *array, *index, &dst_locs);
            }

            Op::Call(callee, args) => {
                self.emit_call(*callee as usize, args, &dst_locs);
            }

            Op::If {
                condition,
                then,
                otherwise,
            } => {
                let (c_loc, c_lane) = self.plan.values[condition.0 as usize][0];
                if dst_locs.len() <= 4
                    && scalar_if_is_select_safe(
                        self.module,
                        &then.body,
                        &otherwise.body,
                        &self.types,
                        self.target.features.fma,
                    )
                {
                    self.emit_block(&then.body);
                    self.emit_block(&otherwise.body);
                    let tr = self.plan.values[then.result.0 as usize].clone();
                    let er = self.plan.values[otherwise.result.0 as usize].clone();
                    load_gpr(self.asm, Reg::RDX, c_loc, c_lane);
                    let has_float = dst_locs.iter().any(|&(_, l)| l.is_float());
                    if has_float {
                        self.asm.mov_rr(false, Reg::RAX, Reg::RDX);
                        self.asm.neg(false, Reg::RAX);
                        self.asm.movd_xmm_r(Xmm::XMM0, Reg::RAX);
                        self.asm.pshufd(Xmm::XMM0, Xmm::XMM0, 0x00);
                    }
                    for (k, &(d, lane)) in dst_locs.iter().enumerate() {
                        if lane.is_float() {
                            load_fpr(self.asm, Xmm::XMM14, er[k].0, lane);
                            load_fpr(self.asm, Xmm::XMM15, tr[k].0, lane);
                            self.asm.blendvps(Xmm::XMM14, Xmm::XMM15);
                            regalloc::store_fpr(self.asm, d, Xmm::XMM14, lane);
                        } else {
                            load_gpr(self.asm, Reg::RAX, er[k].0, lane);
                            load_gpr(self.asm, Reg::RCX, tr[k].0, lane);
                            self.asm.test_rr(false, Reg::RDX, Reg::RDX);
                            self.asm.cmov(lane.is_wide(), Cc::Ne, Reg::RAX, Reg::RCX);
                            store_gpr(self.asm, d, Reg::RAX, lane);
                        }
                    }
                    return;
                }
                let rc = regalloc::read_gpr(self.asm, c_loc, c_lane, Reg::RAX);
                let else_lbl = self.asm.label();
                let join_lbl = self.asm.label();
                self.asm.test_rr(false, rc, rc);
                self.asm.jcc(Cc::E, else_lbl);

                self.emit_block(&then.body);
                let then_res = self.plan.values[then.result.0 as usize].clone();
                let moves: Vec<_> = dst_locs
                    .iter()
                    .zip(&then_res)
                    .map(|(&(d, lane), &(s, _))| (d, s, lane))
                    .collect();
                emit_parallel_moves(self.asm, &moves);
                self.asm.jmp(join_lbl);

                self.asm.bind(else_lbl);
                self.emit_block(&otherwise.body);
                let else_res = self.plan.values[otherwise.result.0 as usize].clone();
                let moves: Vec<_> = dst_locs
                    .iter()
                    .zip(&else_res)
                    .map(|(&(d, lane), &(s, _))| (d, s, lane))
                    .collect();
                emit_parallel_moves(self.asm, &moves);

                self.asm.bind(join_lbl);
            }

            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                self.emit_match(ty, *scrutinee, arms, otherwise, &dst_locs);
            }

            Op::Loop {
                count,
                bound,
                init,
                until,
                body,
            } => {
                self.emit_loop(id, *count, *bound, *init, until.as_ref(), body, &dst_locs);
            }

            Op::Each { count, body } => {
                self.emit_each(id, ty, *count, body, &dst_locs);
            }

            Op::Carried => {
                if self.plan.aliased[id.0 as usize] {
                    return;
                }
                let carried = self
                    .loops
                    .last()
                    .or(self.scan_state.as_ref())
                    .expect("carried inside loop or scan")
                    .0
                    .clone();
                let moves: Vec<_> = dst_locs
                    .iter()
                    .zip(&carried)
                    .map(|(&(d, lane), &(s, _))| (d, s, lane))
                    .collect();
                emit_parallel_moves(self.asm, &moves);
            }

            Op::Index => {
                let idx_loc = self
                    .loops
                    .last()
                    .or(self.scan_state.as_ref())
                    .expect("index inside loop, each, or scan")
                    .1;
                let (d, lane) = dst_locs[0];
                emit_parallel_moves(self.asm, &[(d, idx_loc, lane)]);
            }

            Op::Coord => {
                let c = self.coords.expect("coord() in entry point");
                // 32-bit load zero-extends `u32` into 64-bit `RAX`; 64-bit `cvtsi2ss` is exact for all `u32`!
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, c.x_off);
                self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                regalloc::store_fpr(self.asm, dst_locs[0].0, Xmm::XMM14, Lane::F32);
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, c.y_off);
                self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                regalloc::store_fpr(self.asm, dst_locs[1].0, Xmm::XMM14, Lane::F32);
                if ty == Type::Vec3 {
                    self.asm.mov_rm(false, Reg::RAX, Reg::RSP, c.z_off);
                    self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                    regalloc::store_fpr(self.asm, dst_locs[2].0, Xmm::XMM14, Lane::F32);
                }
            }

            Op::Domain => {
                self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::WIDTH);
                match ty {
                    Type::Int => store_gpr(self.asm, dst_locs[0].0, Reg::RAX, Lane::I32),
                    Type::Vec2 => {
                        self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                        regalloc::store_fpr(self.asm, dst_locs[0].0, Xmm::XMM14, Lane::F32);
                        self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::HEIGHT);
                        self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                        regalloc::store_fpr(self.asm, dst_locs[1].0, Xmm::XMM14, Lane::F32);
                    }
                    _ => {
                        self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                        regalloc::store_fpr(self.asm, dst_locs[0].0, Xmm::XMM14, Lane::F32);
                        self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::HEIGHT);
                        self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                        regalloc::store_fpr(self.asm, dst_locs[1].0, Xmm::XMM14, Lane::F32);
                        self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::DEPTH);
                        self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                        regalloc::store_fpr(self.asm, dst_locs[2].0, Xmm::XMM14, Lane::F32);
                    }
                }
            }

            Op::Element => {
                self.emit_element_index(Reg::RAX);
                store_gpr(self.asm, dst_locs[0].0, Reg::RAX, Lane::I32);
            }

            Op::Time => {
                self.asm.movss_rm(Xmm::XMM14, Reg::R12, offsets::TIME);
                regalloc::store_fpr(self.asm, dst_locs[0].0, Xmm::XMM14, Lane::F32);
            }
            Op::Clock => {
                self.asm.movsd_rm(Xmm::XMM14, Reg::R12, offsets::CLOCK);
                regalloc::store_fpr(self.asm, dst_locs[0].0, Xmm::XMM14, Lane::F64);
            }
            Op::Rate => {
                self.asm.movss_rm(Xmm::XMM14, Reg::R12, offsets::RATE);
                regalloc::store_fpr(self.asm, dst_locs[0].0, Xmm::XMM14, Lane::F32);
            }
            Op::Queued => {
                self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::QUEUED);
                store_gpr(self.asm, dst_locs[0].0, Reg::RAX, Lane::I32);
            }
            Op::Pointer => {
                self.asm.movss_rm(Xmm::XMM14, Reg::R12, offsets::POINTER);
                regalloc::store_fpr(self.asm, dst_locs[0].0, Xmm::XMM14, Lane::F32);
                self.asm
                    .movss_rm(Xmm::XMM14, Reg::R12, offsets::POINTER + 4);
                regalloc::store_fpr(self.asm, dst_locs[1].0, Xmm::XMM14, Lane::F32);
            }
            Op::Wheel => {
                self.asm.movss_rm(Xmm::XMM14, Reg::R12, offsets::WHEEL);
                regalloc::store_fpr(self.asm, dst_locs[0].0, Xmm::XMM14, Lane::F32);
                self.asm.movss_rm(Xmm::XMM14, Reg::R12, offsets::WHEEL + 4);
                regalloc::store_fpr(self.asm, dst_locs[1].0, Xmm::XMM14, Lane::F32);
            }
            Op::Pads => {
                self.asm.mov_rm(false, Reg::RAX, Reg::R12, offsets::PADS);
                store_gpr(self.asm, dst_locs[0].0, Reg::RAX, Lane::I32);
            }
            Op::Window => {
                self.asm.movss_rm(Xmm::XMM14, Reg::R12, offsets::WINDOW);
                regalloc::store_fpr(self.asm, dst_locs[0].0, Xmm::XMM14, Lane::F32);
                self.asm.movss_rm(Xmm::XMM14, Reg::R12, offsets::WINDOW + 4);
                regalloc::store_fpr(self.asm, dst_locs[1].0, Xmm::XMM14, Lane::F32);
            }
            Op::Scale => {
                self.asm.movss_rm(Xmm::XMM14, Reg::R12, offsets::SCALE);
                regalloc::store_fpr(self.asm, dst_locs[0].0, Xmm::XMM14, Lane::F32);
            }
            Op::Stick(which) => {
                let (w_loc, w_lane) = self.plan.values[which.0 as usize][0];
                load_gpr(self.asm, Reg::RAX, w_loc, w_lane);
                self.asm.cmp_ri(false, Reg::RAX, 3);
                let in_range = self.asm.label();
                let done = self.asm.label();
                self.asm.jcc(Cc::B, in_range);
                self.asm.pxor(Xmm::XMM14, Xmm::XMM14);
                self.asm.pxor(Xmm::XMM15, Xmm::XMM15);
                self.asm.jmp(done);
                self.asm.bind(in_range);
                self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
                self.asm
                    .lea_sib(Reg::RDX, Reg::R12, Reg::RAX, 3, offsets::STICKS);
                self.asm.movss_rm(Xmm::XMM14, Reg::RDX, 0);
                self.asm.movss_rm(Xmm::XMM15, Reg::RDX, 4);
                self.asm.bind(done);
                regalloc::store_fpr(self.asm, dst_locs[0].0, Xmm::XMM14, Lane::F32);
                regalloc::store_fpr(self.asm, dst_locs[1].0, Xmm::XMM15, Lane::F32);
            }
            Op::PointerDown => {
                let (a0, a1) = if self.target.win64 {
                    (Reg::RCX, Reg::RDX)
                } else {
                    (Reg::RDI, Reg::RSI)
                };
                self.asm.mov_rr(true, a0, Reg::R12);
                self.asm.xor_rr(false, a1, a1);
                self.asm
                    .call_abs(crate::entelechy_jit_button as *const () as usize, Reg::R11);
                store_gpr(self.asm, dst_locs[0].0, Reg::RAX, Lane::I32);
            }
            Op::Button(code) => {
                let (c_loc, c_lane) = self.plan.values[code.0 as usize][0];
                let (a0, a1) = if self.target.win64 {
                    (Reg::RCX, Reg::RDX)
                } else {
                    (Reg::RDI, Reg::RSI)
                };
                load_gpr(self.asm, a1, c_loc, c_lane);
                self.asm.mov_rr(true, a0, Reg::R12);
                self.asm
                    .call_abs(crate::entelechy_jit_button as *const () as usize, Reg::R11);
                store_gpr(self.asm, dst_locs[0].0, Reg::RAX, Lane::I32);
            }
            Op::Key(code) => {
                let (c_loc, c_lane) = self.plan.values[code.0 as usize][0];
                let (a0, a1) = if self.target.win64 {
                    (Reg::RCX, Reg::RDX)
                } else {
                    (Reg::RDI, Reg::RSI)
                };
                load_gpr(self.asm, a1, c_loc, c_lane);
                self.asm.mov_rr(true, a0, Reg::R12);
                self.asm
                    .call_abs(crate::entelechy_jit_key as *const () as usize, Reg::R11);
                store_gpr(self.asm, dst_locs[0].0, Reg::RAX, Lane::I32);
            }
            Op::Typed(k) => {
                let (k_loc, k_lane) = self.plan.values[k.0 as usize][0];
                let (a0, a1) = if self.target.win64 {
                    (Reg::RCX, Reg::RDX)
                } else {
                    (Reg::RDI, Reg::RSI)
                };
                load_gpr(self.asm, a1, k_loc, k_lane);
                self.asm.mov_rr(true, a0, Reg::R12);
                self.asm
                    .call_abs(crate::entelechy_jit_typed as *const () as usize, Reg::R11);
                store_gpr(self.asm, dst_locs[0].0, Reg::RAX, Lane::I32);
            }

            Op::Count(input) => {
                if let Some(sv) = self.settled_views[*input as usize] {
                    self.asm.mov_rm(false, Reg::RAX, Reg::RSP, sv.count_off);
                } else if let Some(lv) = self.light_views[*input as usize] {
                    self.asm.mov_rm(false, Reg::RAX, Reg::RSP, lv.count_off);
                } else {
                    self.load_view_ptr(Reg::R11, *input);
                    self.asm
                        .mov_rm(false, Reg::RAX, Reg::R11, offsets::VIEW_COUNT);
                }
                store_gpr(self.asm, dst_locs[0].0, Reg::RAX, Lane::I32);
            }

            Op::Size(input) => {
                self.load_view_ptr(Reg::R11, *input);
                self.asm
                    .mov_rm(false, Reg::RAX, Reg::R11, offsets::VIEW_WIDTH);
                match ty {
                    Type::Int => store_gpr(self.asm, dst_locs[0].0, Reg::RAX, Lane::I32),
                    Type::Vec2 => {
                        self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                        regalloc::store_fpr(self.asm, dst_locs[0].0, Xmm::XMM14, Lane::F32);
                        self.asm
                            .mov_rm(false, Reg::RAX, Reg::R11, offsets::VIEW_HEIGHT);
                        self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                        regalloc::store_fpr(self.asm, dst_locs[1].0, Xmm::XMM14, Lane::F32);
                    }
                    _ => {
                        self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                        regalloc::store_fpr(self.asm, dst_locs[0].0, Xmm::XMM14, Lane::F32);
                        self.asm
                            .mov_rm(false, Reg::RAX, Reg::R11, offsets::VIEW_HEIGHT);
                        self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                        regalloc::store_fpr(self.asm, dst_locs[1].0, Xmm::XMM14, Lane::F32);
                        self.asm
                            .mov_rm(false, Reg::RAX, Reg::R11, offsets::VIEW_DEPTH);
                        self.asm.cvtsi2ss(true, Xmm::XMM14, Reg::RAX);
                        regalloc::store_fpr(self.asm, dst_locs[2].0, Xmm::XMM14, Lane::F32);
                    }
                }
            }

            Op::Sample(input) => ops::emit_sample(self, *input, &dst_locs),
            Op::At(input, address) => ops::emit_at(self, id, *input, *address, &dst_locs),
            Op::Part { input, at, path } => ops::emit_part(self, id, *input, *at, path, &dst_locs),
            Op::AtLinear(input, position) => {
                ops::emit_at_linear(self, *input, *position, &dst_locs)
            }
            Op::AtFiltered {
                input,
                at,
                repeat,
                lod,
                grad,
            } => ops::emit_at_filtered(self, *input, *at, *repeat, *lod, *grad, &dst_locs),
            Op::Put(input, address, value) => {
                ops::emit_put(self, *input, *address, *value, ty, &dst_locs)
            }
            Op::Emit(pair) => {
                self.may_fail = true;
                let src = self.plan.values[pair.0 as usize].clone();
                let mut off = 0i32;
                let mut word_count = 0u32;
                for &(loc, lane) in &src {
                    if lane.is_float() {
                        load_fpr(self.asm, Xmm::XMM14, loc, lane);
                        if lane.is_wide() {
                            self.asm
                                .movsd_mr(Reg::RSP, self.scratch_off + off, Xmm::XMM14);
                        } else {
                            self.asm
                                .movss_mr(Reg::RSP, self.scratch_off + off, Xmm::XMM14);
                        }
                    } else {
                        load_gpr(self.asm, Reg::RAX, loc, lane);
                        self.asm
                            .mov_mr(lane.is_wide(), Reg::RSP, self.scratch_off + off, Reg::RAX);
                    }
                    off += lane.bytes() as i32;
                    word_count += lane.bytes() / 4;
                }
                self.emit_element_index(Reg::RAX);
                if self.target.win64 {
                    self.asm.mov_rr(false, Reg::RDX, Reg::RAX);
                    self.asm.mov_rr(true, Reg::RCX, Reg::R12);
                    self.asm.lea(Reg::R8, Reg::RSP, self.scratch_off);
                    self.asm.mov_imm32(Reg::R9, word_count);
                } else {
                    self.asm.mov_rr(false, Reg::RSI, Reg::RAX);
                    self.asm.mov_rr(true, Reg::RDI, Reg::R12);
                    self.asm.lea(Reg::RDX, Reg::RSP, self.scratch_off);
                    self.asm.mov_imm32(Reg::RCX, word_count);
                }
                self.asm
                    .call_abs(crate::entelechy_jit_emit as *const () as usize, Reg::R11);
                let moves: Vec<_> = dst_locs
                    .iter()
                    .zip(&src)
                    .map(|(&(d, lane), &(s, _))| (d, s, lane))
                    .collect();
                emit_parallel_moves(self.asm, &moves);
            }

            Op::Spend(loop_val) => {
                let ran_loc = self.plan.loop_idx[&loop_val.0];
                load_gpr(self.asm, Reg::RAX, ran_loc, Lane::I32);
                if let Some((count_off, _, _)) = self.work_slots {
                    self.asm.mov_rm(false, Reg::RCX, Reg::RSP, count_off);
                    self.asm.add_rr(false, Reg::RCX, Reg::RAX);
                    self.asm.mov_mr(false, Reg::RSP, count_off, Reg::RCX);
                }
                store_gpr(self.asm, dst_locs[0].0, Reg::RAX, Lane::I32);
            }

            Op::Look => self.emit_look(dst_locs[0].0),

            Op::Lane => {
                let off = self.running_lane_off.expect("lane() inside Op::Lanes");
                self.asm.mov_rm(false, Reg::RAX, Reg::RSP, off);
                store_gpr(self.asm, dst_locs[0].0, Reg::RAX, Lane::I32);
            }
            Op::Exchange(..) => unreachable!("Mode::Group lowered by entelechy_ir::lanes"),
            Op::Lanes { body } => self.emit_lanes(id, ty, body, &dst_locs),
            Op::Meet(_) => self.emit_meet(dst_locs[0].0),
        }
    }

    pub(crate) fn load_view_ptr(&mut self, dst: Reg, input: u32) {
        let off = (input as i32) * (offsets::VIEW_SIZE as i32);
        self.asm.lea(dst, Reg::R13, off);
    }

    fn emit_subscript(
        &mut self,
        id: entelechy_ir::ValueId,
        ty: Type,
        array: entelechy_ir::ValueId,
        index: entelechy_ir::ValueId,
        dst_locs: &[(Loc, Lane)],
    ) {
        let count = match self.types[array.0 as usize] {
            Type::Struct(si) => self.module.structs[si as usize].fields.len(),
            other => other
                .order()
                .or(other.lanes().map(|(n, _)| n))
                .map_or(1, usize::from),
        };
        let elem_lanes = layout::lanes(self.module, ty);
        let elem_bytes = byte_size(&elem_lanes);

        // Determine base pointer into `RDX`.
        let arr_locs = self.plan.values[array.0 as usize].clone();
        if let Some(const_words) = self.constants.get(&array.0).cloned()
            && matches!(self.types[array.0 as usize], Type::Struct(_))
        {
            let lbl = *self.const_array_labels.entry(array.0).or_insert_with(|| {
                let l = self.asm.label();
                self.rodata_tables.push((l, const_words));
                l
            });
            self.asm.lea_rip(Reg::RDX, lbl);
        } else if let Some(base_off) = is_contiguous_stack(&arr_locs) {
            self.asm.lea(Reg::RDX, Reg::RSP, base_off);
        } else {
            let mut off = 0i32;
            for &(loc, lane) in &arr_locs {
                if lane.is_float() {
                    load_fpr(self.asm, Xmm::XMM14, loc, lane);
                    if lane.is_wide() {
                        self.asm
                            .movsd_mr(Reg::RSP, self.subscript_tmp_off + off, Xmm::XMM14);
                    } else {
                        self.asm
                            .movss_mr(Reg::RSP, self.subscript_tmp_off + off, Xmm::XMM14);
                    }
                } else {
                    load_gpr(self.asm, Reg::RAX, loc, lane);
                    self.asm.mov_mr(
                        lane.is_wide(),
                        Reg::RSP,
                        self.subscript_tmp_off + off,
                        Reg::RAX,
                    );
                }
                off += lane.bytes() as i32;
            }
            self.asm.lea(Reg::RDX, Reg::RSP, self.subscript_tmp_off);
        }

        let (i_loc, i_lane) = self.plan.values[index.0 as usize][0];
        load_gpr(self.asm, Reg::RAX, i_loc, i_lane);
        if self.safety.in_bounds_subscript.contains(&id) {
            self.elided_checks += 1;
        } else {
            self.asm.xor_rr(false, Reg::RCX, Reg::RCX);
            self.asm.test_rr(false, Reg::RAX, Reg::RAX);
            self.asm.cmov(false, Cc::S, Reg::RAX, Reg::RCX);
            self.asm
                .mov_imm32(Reg::RCX, (count as u32).saturating_sub(1));
            self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
            self.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);
        }

        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
        if elem_bytes.is_power_of_two() && elem_bytes <= 8 {
            self.asm.lea_sib(
                Reg::RDX,
                Reg::RDX,
                Reg::RAX,
                elem_bytes.trailing_zeros() as u8,
                0,
            );
        } else {
            self.asm
                .imul_rri(true, Reg::RAX, Reg::RAX, elem_bytes as i32);
            self.asm.add_rr(true, Reg::RDX, Reg::RAX);
        }

        let mut off = 0i32;
        for &(d, lane) in dst_locs {
            if lane.is_float() {
                if lane.is_wide() {
                    self.asm.movsd_rm(Xmm::XMM14, Reg::RDX, off);
                } else {
                    self.asm.movss_rm(Xmm::XMM14, Reg::RDX, off);
                }
                regalloc::store_fpr(self.asm, d, Xmm::XMM14, lane);
            } else {
                self.asm.mov_rm(lane.is_wide(), Reg::RAX, Reg::RDX, off);
                store_gpr(self.asm, d, Reg::RAX, lane);
            }
            off += lane.bytes() as i32;
        }
    }

    fn emit_call(
        &mut self,
        callee_idx: usize,
        args: &[entelechy_ir::ValueId],
        dst_locs: &[(Loc, Lane)],
    ) {
        if !dst_locs.is_empty() && dst_locs.iter().all(|(l, _)| matches!(l, Loc::Const32(_))) {
            return;
        }
        self.may_fail = true;
        let sync_work = self.fn_uses_work[callee_idx];
        if sync_work {
            self.store_work_to_ctx();
        }

        let mut next_gpr = 0usize;
        let mut next_fpr = 0usize;
        let mut ovf_off = 0i32;
        let mut gpr_moves: Vec<(Loc, Loc, Lane)> = Vec::new();
        let mut fpr_moves: Vec<(Loc, Loc, Lane)> = Vec::new();

        for arg in args {
            let locs = self.plan.values[arg.0 as usize].clone();
            for (loc, lane) in locs {
                if lane.is_float() {
                    if next_fpr < HELPER_ARG_XMMS.len() {
                        fpr_moves.push((Loc::Fpr(HELPER_ARG_XMMS[next_fpr]), loc, lane));
                        next_fpr += 1;
                    } else {
                        if lane.is_wide() {
                            ovf_off = (ovf_off + 7) & !7;
                        }
                        load_fpr(self.asm, Xmm::XMM14, loc, lane);
                        if lane.is_wide() {
                            self.asm
                                .movsd_mr(Reg::RSP, self.call_arg_off + ovf_off, Xmm::XMM14);
                        } else {
                            self.asm
                                .movss_mr(Reg::RSP, self.call_arg_off + ovf_off, Xmm::XMM14);
                        }
                        ovf_off += lane.bytes() as i32;
                    }
                } else if next_gpr < HELPER_ARG_GPRS.len() {
                    gpr_moves.push((Loc::Gpr(HELPER_ARG_GPRS[next_gpr]), loc, lane));
                    next_gpr += 1;
                } else {
                    if lane.is_wide() {
                        ovf_off = (ovf_off + 7) & !7;
                    }
                    load_gpr(self.asm, Reg::RAX, loc, lane);
                    self.asm.mov_mr(
                        lane.is_wide(),
                        Reg::RSP,
                        self.call_arg_off + ovf_off,
                        Reg::RAX,
                    );
                    ovf_off += lane.bytes() as i32;
                }
            }
        }
        emit_parallel_moves(self.asm, &gpr_moves);
        emit_parallel_moves(self.asm, &fpr_moves);

        if !self.fn_reg_return[callee_idx] {
            self.asm.lea(Reg::RAX, Reg::RSP, self.call_out_off);
        }
        if ovf_off > 0 {
            self.asm.lea(Reg::R11, Reg::RSP, self.call_arg_off);
        }
        self.asm.call(self.fn_labels[callee_idx]);

        if self.fn_reg_return[callee_idx] {
            let (d, lane) = dst_locs[0];
            if lane.is_float() {
                regalloc::store_fpr(self.asm, d, Xmm::XMM0, lane);
            } else {
                store_gpr(self.asm, d, Reg::RAX, lane);
            }
        } else {
            let mut off = 0i32;
            for &(d, lane) in dst_locs {
                if lane.is_float() {
                    if lane.is_wide() {
                        self.asm
                            .movsd_rm(Xmm::XMM14, Reg::RSP, self.call_out_off + off);
                    } else {
                        self.asm
                            .movss_rm(Xmm::XMM14, Reg::RSP, self.call_out_off + off);
                    }
                    regalloc::store_fpr(self.asm, d, Xmm::XMM14, lane);
                } else {
                    self.asm
                        .mov_rm(lane.is_wide(), Reg::RAX, Reg::RSP, self.call_out_off + off);
                    store_gpr(self.asm, d, Reg::RAX, lane);
                }
                off += lane.bytes() as i32;
            }
        }

        if sync_work {
            self.load_work_from_ctx();
        }
    }

    fn emit_match(
        &mut self,
        ty: Type,
        scrutinee: entelechy_ir::ValueId,
        arms: &[(Vec<i32>, entelechy_ir::Block)],
        otherwise: &entelechy_ir::Block,
        dst_locs: &[(Loc, Lane)],
    ) {
        let (s_loc, s_lane) = self.plan.values[scrutinee.0 as usize][0];

        if let Some(tbl) = const_match_table(
            self.module,
            ty,
            arms,
            otherwise,
            &self.constants,
            &self.types,
        ) {
            self.const_match_tables += 1;
            let lut_lbl = self.asm.label();
            self.rodata_tables.push((lut_lbl, tbl.words));
            load_gpr(self.asm, Reg::RAX, s_loc, s_lane);
            if tbl.lo != 0 {
                self.asm.sub_ri(false, Reg::RAX, tbl.lo);
            }
            self.asm.mov_imm32(Reg::RCX, tbl.span as u32);
            self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
            self.asm.cmov(false, Cc::A, Reg::RAX, Reg::RCX);
            self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
            self.asm.lea_rip(Reg::RDX, lut_lbl);
            let stride = (tbl.nwords * 4) as u32;
            if stride.is_power_of_two() && stride <= 8 {
                self.asm.lea_sib(
                    Reg::RDX,
                    Reg::RDX,
                    Reg::RAX,
                    stride.trailing_zeros() as u8,
                    0,
                );
            } else {
                self.asm.imul_rri(true, Reg::RAX, Reg::RAX, stride as i32);
                self.asm.add_rr(true, Reg::RDX, Reg::RAX);
            }
            for (k, &(d, lane)) in dst_locs.iter().enumerate() {
                let off = (k * 4) as i32;
                if lane.is_float() {
                    self.asm.movss_rm(Xmm::XMM14, Reg::RDX, off);
                    regalloc::store_fpr(self.asm, d, Xmm::XMM14, lane);
                } else {
                    self.asm.mov_rm(false, Reg::RAX, Reg::RDX, off);
                    store_gpr(self.asm, d, Reg::RAX, lane);
                }
            }
            return;
        }

        let join_lbl = self.asm.label();
        let default_lbl = self.asm.label();
        let arm_lbls: Vec<Label> = (0..arms.len()).map(|_| self.asm.label()).collect();

        let all: Vec<(i32, usize)> = arms
            .iter()
            .enumerate()
            .flat_map(|(i, (vals, _))| vals.iter().map(move |&v| (v, i)))
            .collect();
        let dense_bounds = all
            .iter()
            .fold(None, |b: Option<(i32, i32)>, &(v, _)| {
                Some(b.map_or((v, v), |(lo, hi)| (lo.min(v), hi.max(v))))
            })
            .and_then(|(lo, hi)| {
                let span = hi as i64 - lo as i64 + 1;
                (all.len() >= 3 && (3..=512).contains(&span) && span as usize <= all.len() * 4 + 16)
                    .then_some((lo, span as usize))
            });

        load_gpr(self.asm, Reg::RAX, s_loc, s_lane);
        if let Some((lo, span)) = dense_bounds {
            let jt_lbl = self.asm.label();
            let mut entries = vec![default_lbl; span];
            for &(v, idx) in &all {
                entries[(v as i64 - lo as i64) as usize] = arm_lbls[idx];
            }
            self.jump_tables.push((jt_lbl, entries));

            if lo != 0 {
                self.asm.sub_ri(false, Reg::RAX, lo);
            }
            self.asm.cmp_ri(false, Reg::RAX, span as i32);
            self.asm.jcc(Cc::Ae, default_lbl);
            self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
            self.asm.lea_rip(Reg::RDX, jt_lbl);
            self.asm.movsxd_rm_sib(Reg::RCX, Reg::RDX, Reg::RAX, 2);
            self.asm.add_rr(true, Reg::RDX, Reg::RCX);
            self.asm.jmp_r(Reg::RDX);
        } else {
            for &(v, idx) in &all {
                self.asm.cmp_ri(false, Reg::RAX, v);
                self.asm.jcc(Cc::E, arm_lbls[idx]);
            }
            self.asm.jmp(default_lbl);
        }

        for (arm_lbl, (_, arm)) in arm_lbls.iter().zip(arms) {
            self.asm.bind(*arm_lbl);
            self.emit_block(&arm.body);
            let res = self.plan.values[arm.result.0 as usize].clone();
            let moves: Vec<_> = dst_locs
                .iter()
                .zip(&res)
                .map(|(&(d, lane), &(s, _))| (d, s, lane))
                .collect();
            emit_parallel_moves(self.asm, &moves);
            self.asm.jmp(join_lbl);
        }

        self.asm.bind(default_lbl);
        self.emit_block(&otherwise.body);
        let res = self.plan.values[otherwise.result.0 as usize].clone();
        let moves: Vec<_> = dst_locs
            .iter()
            .zip(&res)
            .map(|(&(d, lane), &(s, _))| (d, s, lane))
            .collect();
        emit_parallel_moves(self.asm, &moves);
        self.asm.bind(join_lbl);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_loop(
        &mut self,
        id: entelechy_ir::ValueId,
        count: u32,
        bound: Option<entelechy_ir::ValueId>,
        init: entelechy_ir::ValueId,
        until: Option<&entelechy_ir::Block>,
        body: &entelechy_ir::Block,
        dst_locs: &[(Loc, Lane)],
    ) {
        let init_locs = self.plan.values[init.0 as usize].clone();
        let init_moves: Vec<_> = dst_locs
            .iter()
            .zip(&init_locs)
            .map(|(&(d, lane), &(s, _))| (d, s, lane))
            .collect();
        emit_parallel_moves(self.asm, &init_moves);

        let idx_loc = self.plan.loop_idx[&id.0];
        if let Loc::Gpr(ri) = idx_loc {
            self.asm.xor_rr(false, ri, ri);
        } else {
            self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
            store_gpr(self.asm, idx_loc, Reg::RAX, Lane::I32);
        }

        let exit_lbl = self.asm.label();
        let limit_loc = if let Some(b_id) = bound {
            let lim_loc = self.plan.loop_limit[&id.0];
            let (b_loc, b_lane) = self.plan.values[b_id.0 as usize][0];
            load_gpr(self.asm, Reg::RAX, b_loc, b_lane);
            self.asm.test_rr(false, Reg::RAX, Reg::RAX);
            self.asm.jcc(Cc::Le, exit_lbl);
            self.asm.mov_imm32(Reg::RCX, count);
            self.asm.cmp_rr(false, Reg::RAX, Reg::RCX);
            self.asm.cmov(false, Cc::G, Reg::RAX, Reg::RCX);
            store_gpr(self.asm, lim_loc, Reg::RAX, Lane::I32);
            Some(lim_loc)
        } else {
            if count == 0 {
                self.asm.jmp(exit_lbl);
            }
            None
        };

        let hdr_lbl = self.asm.label();
        self.asm.bind(hdr_lbl);
        self.loops.push((dst_locs.to_vec(), idx_loc));

        if let Some(u_block) = until {
            let ulen = u_block.body.len();
            if ulen >= 2
                && let Op::Binary(entelechy_ir::BinaryOp::BitAnd, bx, bm) =
                    u_block.body[ulen - 2].op
                && self.use_counts[u_block.body[ulen - 2].id.0 as usize] == 1
                && self.plan.values[u_block.body[ulen - 2].id.0 as usize].len() == 1
                && u_block.body[ulen - 1].id == u_block.result
                && self.use_counts[u_block.body[ulen - 1].id.0 as usize] == 1
                && ops::is_fusable_cond(self, &u_block.body[ulen - 1])
                && let Op::Binary(
                    entelechy_ir::BinaryOp::Equal | entelechy_ir::BinaryOp::NotEqual,
                    ca,
                    cb,
                ) = u_block.body[ulen - 1].op
                && ((ca == u_block.body[ulen - 2].id
                    && self.plan.values[cb.0 as usize][0].0 == Loc::Const32(0))
                    || (cb == u_block.body[ulen - 2].id
                        && self.plan.values[ca.0 as usize][0].0 == Loc::Const32(0)))
            {
                self.emit_block(&u_block.body[..ulen - 2]);
                let cc = ops::emit_compare_flags(
                    self,
                    &u_block.body[ulen - 1],
                    Some((u_block.body[ulen - 2].id, bx, bm)),
                );
                self.asm.jcc(cc, exit_lbl);
            } else if ulen >= 1
                && u_block.body[ulen - 1].id == u_block.result
                && self.use_counts[u_block.body[ulen - 1].id.0 as usize] == 1
                && ops::is_fusable_cond(self, &u_block.body[ulen - 1])
            {
                self.emit_block(&u_block.body[..ulen - 1]);
                let cc = ops::emit_compare_flags(self, &u_block.body[ulen - 1], None);
                self.asm.jcc(cc, exit_lbl);
            } else {
                self.emit_block(&u_block.body);
                let (u_loc, u_lane) = self.plan.values[u_block.result.0 as usize][0];
                let ru = regalloc::read_gpr(self.asm, u_loc, u_lane, Reg::RAX);
                self.asm.test_rr(false, ru, ru);
                self.asm.jcc(Cc::Ne, exit_lbl);
            }
        }

        self.emit_block(&body.body);
        let next_locs = self.plan.values[body.result.0 as usize].clone();
        let step_moves: Vec<_> = dst_locs
            .iter()
            .zip(&next_locs)
            .map(|(&(d, lane), &(s, _))| (d, s, lane))
            .collect();
        emit_parallel_moves(self.asm, &step_moves);

        let idx_reg = if let Loc::Gpr(ri) = idx_loc {
            self.asm.add_ri(false, ri, 1);
            ri
        } else {
            load_gpr(self.asm, Reg::RAX, idx_loc, Lane::I32);
            self.asm.add_ri(false, Reg::RAX, 1);
            store_gpr(self.asm, idx_loc, Reg::RAX, Lane::I32);
            Reg::RAX
        };
        if let Some(lim_loc) = limit_loc {
            let rlim = regalloc::read_gpr(self.asm, lim_loc, Lane::I32, Reg::RCX);
            self.asm.cmp_rr(false, idx_reg, rlim);
        } else {
            self.asm.cmp_ri(false, idx_reg, count as i32);
        }
        self.asm.jcc(Cc::B, hdr_lbl);

        self.loops.pop();
        self.asm.bind(exit_lbl);
    }

    fn emit_each(
        &mut self,
        id: entelechy_ir::ValueId,
        ty: Type,
        count: u32,
        body: &entelechy_ir::Block,
        dst_locs: &[(Loc, Lane)],
    ) {
        let base_off = self.plan.array_slots[&id.0];
        let array_lanes = layout::lanes(self.module, ty);
        let elem_lanes = &array_lanes[..array_lanes.len() / count as usize];
        let stride = byte_size(elem_lanes);
        let idx_loc = self.plan.loop_idx[&id.0];

        self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
        store_gpr(self.asm, idx_loc, Reg::RAX, Lane::I32);

        let carried = self
            .loops
            .last()
            .or(self.scan_state.as_ref())
            .map(|(c, _)| c.clone())
            .unwrap_or_default();

        let hdr_lbl = self.asm.label();
        self.asm.bind(hdr_lbl);
        self.loops.push((carried, idx_loc));

        self.emit_block(&body.body);
        let elem_locs = self.plan.values[body.result.0 as usize].clone();

        load_gpr(self.asm, Reg::RAX, idx_loc, Lane::I32);
        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);
        self.asm.imul_rri(true, Reg::RAX, Reg::RAX, stride as i32);
        self.asm.lea(Reg::RDX, Reg::RSP, base_off);
        self.asm.add_rr(true, Reg::RDX, Reg::RAX);

        for (&(loc, lane), off) in elem_locs.iter().zip(byte_offsets(elem_lanes)) {
            if lane.is_float() {
                load_fpr(self.asm, Xmm::XMM14, loc, lane);
                if lane.is_wide() {
                    self.asm.movsd_mr(Reg::RDX, off as i32, Xmm::XMM14);
                } else {
                    self.asm.movss_mr(Reg::RDX, off as i32, Xmm::XMM14);
                }
            } else {
                load_gpr(self.asm, Reg::RAX, loc, lane);
                self.asm
                    .mov_mr(lane.is_wide(), Reg::RDX, off as i32, Reg::RAX);
            }
        }

        let idx_reg = if let Loc::Gpr(ri) = idx_loc {
            self.asm.add_ri(false, ri, 1);
            ri
        } else {
            load_gpr(self.asm, Reg::RAX, idx_loc, Lane::I32);
            self.asm.add_ri(false, Reg::RAX, 1);
            store_gpr(self.asm, idx_loc, Reg::RAX, Lane::I32);
            Reg::RAX
        };
        self.asm.cmp_ri(false, idx_reg, count as i32);
        self.asm.jcc(Cc::B, hdr_lbl);

        self.loops.pop();
        debug_assert!(dst_locs.iter().all(|(l, _)| matches!(l, Loc::Stack(_))));
    }

    fn emit_look(&mut self, dst: Loc) {
        let (Some(budget), Some((count_off, next_off, seen_off))) = (self.budget, self.work_slots)
        else {
            self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
            store_gpr(self.asm, dst, Reg::RAX, Lane::I32);
            return;
        };
        let done_lbl = self.asm.label();
        let exhausted_lbl = self.asm.label();
        let overrun_lbl = self.asm.label();

        self.asm.xor_rr(false, Reg::RAX, Reg::RAX); // stop = 0
        self.asm.mov_rm(false, Reg::RCX, Reg::RSP, count_off);
        self.asm.mov_rm(false, Reg::RDX, Reg::RSP, next_off);
        self.asm.cmp_rr(false, Reg::RCX, Reg::RDX);
        self.asm.jcc(Cc::B, done_lbl);

        self.asm.mov_imm32(Reg::R11, budget);
        self.asm.cmp_rr(false, Reg::RCX, Reg::R11);
        self.asm.jcc(Cc::A, exhausted_lbl);

        // filled = (work >> shift) - (seen >> shift)
        let shift = entelechy_ir::WORK_BLOCK.trailing_zeros() as u8;
        self.asm.mov_rr(false, Reg::RDX, Reg::RCX);
        self.asm.shr_ri(false, Reg::RDX, shift);
        self.asm.mov_rm(false, Reg::R11, Reg::RSP, seen_off);
        self.asm.shr_ri(false, Reg::R11, shift);
        self.asm.sub_rr(false, Reg::RDX, Reg::R11); // EDX = filled

        // Atomic `LOCK XADD [run_blocks], filled`: returns old value in RAX -> total = old + filled!
        self.asm.mov_rr(false, Reg::RAX, Reg::RDX);
        self.asm
            .mov_rm(true, Reg::R11, Reg::R12, offsets::RUN_BLOCKS);
        self.asm.lock_xadd_mr(false, Reg::R11, 0, Reg::RAX);
        self.asm.add_rr(false, Reg::RAX, Reg::RDX); // EAX = total

        self.asm
            .mov_rm(false, Reg::R11, Reg::R12, offsets::RUN_LIMIT);
        self.asm.cmp_rr(false, Reg::RAX, Reg::R11);
        self.asm.jcc(Cc::A, overrun_lbl);

        // Still under run limit: advance `seen` & `next` (`RCX` still holds `work`).
        self.set_work_count_from(Reg::RCX, Reg::RCX);
        self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
        self.asm.jmp(done_lbl);

        self.asm.bind(overrun_lbl);
        self.emit_record_failure_inline(failure::OVERRUN);
        self.asm.mov_imm32(Reg::RCX, budget.wrapping_add(1));
        self.asm.mov_mr(false, Reg::RSP, count_off, Reg::RCX);
        self.asm.mov_imm32(Reg::RAX, 1);
        self.asm.jmp(done_lbl);

        self.asm.bind(exhausted_lbl);
        self.emit_record_failure_inline(failure::EXHAUSTED);
        self.asm.mov_imm32(Reg::RAX, 1);

        self.asm.bind(done_lbl);
        store_gpr(self.asm, dst, Reg::RAX, Lane::I32);
    }

    fn emit_lanes(
        &mut self,
        id: entelechy_ir::ValueId,
        ty: Type,
        body: &entelechy_ir::Block,
        dst_locs: &[(Loc, Lane)],
    ) {
        let g = self.group.expect("Op::Lanes in Mode::Group");
        let base_off = self.plan.array_slots[&id.0];
        let array_lanes = layout::lanes(self.module, ty);
        let elem_lanes = &array_lanes[..array_lanes.len() / g.size as usize];
        let stride = byte_size(elem_lanes);
        let idx_loc = self.plan.loop_idx[&id.0];

        self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
        store_gpr(self.asm, idx_loc, Reg::RAX, Lane::I32);

        let hdr_lbl = self.asm.label();
        let latch_lbl = self.asm.label();
        let ok_err_lbl = self.asm.label();

        self.asm.bind(hdr_lbl);
        load_gpr(self.asm, Reg::RAX, idx_loc, Lane::I32);
        self.asm.mov_mr(false, Reg::RSP, g.lane_off, Reg::RAX);
        self.asm.mov_rr(false, Reg::RAX, Reg::RAX);

        // Skip lane if `failed[lane] != 0`.
        self.asm
            .mov_rm_sib(false, Reg::RCX, Reg::RSP, Reg::RAX, 2, g.failed_off);
        self.asm.test_rr(false, Reg::RCX, Reg::RCX);
        self.asm.jcc(Cc::Ne, latch_lbl);

        // Compute lane `(x, y, z)` from `element = first + lane`.
        let around_coords = self.coords;
        self.asm.mov_rm(false, Reg::RCX, Reg::RSP, g.first_off);
        self.asm.add_rr(false, Reg::RAX, Reg::RCX); // element
        self.asm.xor_rr(false, Reg::RDX, Reg::RDX);
        self.asm.mov_rm(false, Reg::RCX, Reg::R12, offsets::WIDTH);
        self.asm.div(false, Reg::RCX); // EAX = row, EDX = x
        self.asm.mov_mr(false, Reg::RSP, g.lane_x_off, Reg::RDX);
        self.asm.xor_rr(false, Reg::RDX, Reg::RDX);
        self.asm.mov_rm(false, Reg::RCX, Reg::R12, offsets::HEIGHT);
        self.asm.div(false, Reg::RCX); // EAX = z, EDX = y
        self.asm.mov_mr(false, Reg::RSP, g.lane_z_off, Reg::RAX);
        self.asm.mov_mr(false, Reg::RSP, g.lane_y_off, Reg::RDX);
        self.coords = Some(CoordSlots {
            x_off: g.lane_x_off,
            y_off: g.lane_y_off,
            z_off: g.lane_z_off,
        });

        if self.work_slots.is_some() {
            self.asm.mov_rm(false, Reg::RDX, Reg::RSP, g.lane_off);
            self.asm
                .mov_rm_sib(false, Reg::RAX, Reg::RSP, Reg::RDX, 2, g.work_off);
            self.asm
                .mov_rm_sib(false, Reg::RCX, Reg::RSP, Reg::RDX, 2, g.seen_off);
            self.set_work_count_from(Reg::RAX, Reg::RCX);
        }

        let prev_lane = self.running_lane_off.replace(g.lane_off);
        self.emit_block(&body.body);
        self.running_lane_off = prev_lane;
        self.coords = around_coords;

        // Store lane result into `base_off + lane * stride`.
        let elem_locs = self.plan.values[body.result.0 as usize].clone();
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, g.lane_off);
        self.asm.imul_rri(true, Reg::RAX, Reg::RAX, stride as i32);
        self.asm.lea(Reg::RDX, Reg::RSP, base_off);
        self.asm.add_rr(true, Reg::RDX, Reg::RAX);
        for (&(loc, lane), off) in elem_locs.iter().zip(byte_offsets(elem_lanes)) {
            if lane.is_float() {
                load_fpr(self.asm, Xmm::XMM14, loc, lane);
                if lane.is_wide() {
                    self.asm.movsd_mr(Reg::RDX, off as i32, Xmm::XMM14);
                } else {
                    self.asm.movss_mr(Reg::RDX, off as i32, Xmm::XMM14);
                }
            } else {
                load_gpr(self.asm, Reg::RAX, loc, lane);
                self.asm
                    .mov_mr(lane.is_wide(), Reg::RDX, off as i32, Reg::RAX);
            }
        }

        if let Some((count_off, _, seen_off)) = self.work_slots {
            self.asm.mov_rm(false, Reg::RDX, Reg::RSP, g.lane_off);
            self.asm.mov_rm(false, Reg::RAX, Reg::RSP, count_off);
            self.asm.mov_rm(false, Reg::RCX, Reg::RSP, seen_off);
            self.asm
                .mov_mr_sib(false, Reg::RSP, Reg::RDX, 2, g.work_off, Reg::RAX);
            self.asm
                .mov_mr_sib(false, Reg::RSP, Reg::RDX, 2, g.seen_off, Reg::RCX);
        }

        // Handle lane failure (`ctx.error != 0`).
        self.asm.mov_rm(false, Reg::RCX, Reg::R12, offsets::ERROR);
        self.asm.test_rr(false, Reg::RCX, Reg::RCX);
        self.asm.jcc(Cc::E, ok_err_lbl);
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, g.lane_off);
        self.asm.mov_imm32(Reg::RDX, 1);
        self.asm
            .mov_mr_sib(false, Reg::RSP, Reg::RAX, 2, g.failed_off, Reg::RDX);

        self.asm.mov_rm(false, Reg::RDX, Reg::RSP, g.held_off);
        self.asm.cmp_rr(false, Reg::RAX, Reg::RDX);
        let not_lower = self.asm.label();
        self.asm.jcc(Cc::Ae, not_lower);
        self.asm.mov_rm(false, Reg::R11, Reg::RSP, g.first_off);
        self.asm.add_rr(false, Reg::R11, Reg::RAX);
        self.asm.mov_mr(false, Reg::RSP, g.held_off, Reg::RAX);
        self.asm.mov_mr(false, Reg::RSP, g.held_off + 4, Reg::RCX);
        self.asm.mov_mr(false, Reg::RSP, g.held_off + 8, Reg::R11);
        self.asm.bind(not_lower);
        self.asm.xor_rr(false, Reg::RAX, Reg::RAX);
        self.asm.mov_mr(false, Reg::R12, offsets::ERROR, Reg::RAX);

        self.asm.bind(ok_err_lbl);
        self.asm.bind(latch_lbl);
        load_gpr(self.asm, Reg::RAX, idx_loc, Lane::I32);
        self.asm.add_ri(false, Reg::RAX, 1);
        store_gpr(self.asm, idx_loc, Reg::RAX, Lane::I32);
        self.asm.cmp_ri(false, Reg::RAX, g.size as i32);
        self.asm.jcc(Cc::B, hdr_lbl);

        debug_assert!(dst_locs.iter().all(|(l, _)| matches!(l, Loc::Stack(_))));
    }

    fn emit_meet(&mut self, dst: Loc) {
        let g = self.group.expect("Op::Meet in Mode::Group");
        let go_on = self.asm.label();
        self.asm.mov_rm(false, Reg::RAX, Reg::RSP, g.held_off);
        self.asm.cmp_ri(false, Reg::RAX, g.size as i32);
        self.asm.jcc(Cc::Ae, go_on);
        self.asm.mov_rm(false, Reg::RCX, Reg::RSP, g.held_off + 4);
        self.asm.mov_rm(false, Reg::RDX, Reg::RSP, g.held_off + 8);
        self.asm.mov_mr(false, Reg::R12, offsets::ERROR, Reg::RCX);
        self.asm
            .mov_mr(false, Reg::R12, offsets::ERROR_AT, Reg::RDX);
        self.asm.jmp(self.epilogue);
        self.asm.bind(go_on);
        self.asm.mov_imm32(Reg::RAX, 1);
        store_gpr(self.asm, dst, Reg::RAX, Lane::I32);
    }
}

fn is_contiguous_stack(locs: &[(Loc, Lane)]) -> Option<i32> {
    let first = match locs.first()? {
        (Loc::Stack(off), _) => *off,
        _ => return None,
    };
    let mut expected = first;
    for &(loc, lane) in locs {
        match loc {
            Loc::Stack(off) if off == expected => expected += lane.bytes() as i32,
            _ => return None,
        }
    }
    Some(first)
}

fn collect_input_access_counts(
    body: &[Instruction],
    types: &[Type],
    counts: &mut [u32],
    float_at: &mut HashSet<u32>,
) {
    for inst in body {
        match &inst.op {
            Op::At(i, addr) => {
                counts[*i as usize] = counts[*i as usize].saturating_add(1);
                if types[addr.0 as usize] != Type::Int {
                    float_at.insert(*i);
                }
            }
            Op::Part { input: i, at, .. } => {
                counts[*i as usize] = counts[*i as usize].saturating_add(1);
                if let Some(addr) = at
                    && types[addr.0 as usize] != Type::Int
                {
                    float_at.insert(*i);
                }
            }
            Op::Sample(i) | Op::Count(i) | Op::Size(i) | Op::Put(i, _, _) => {
                counts[*i as usize] = counts[*i as usize].saturating_add(1);
            }
            _ => {}
        }
        inst.op
            .for_each_block(|b| collect_input_access_counts(&b.body, types, counts, float_at));
    }
}

fn body_has_loop(body: &[Instruction]) -> bool {
    for inst in body {
        if matches!(
            inst.op,
            Op::Loop { .. } | Op::Each { .. } | Op::Lanes { .. }
        ) {
            return true;
        }
        if inst.op.any_block(|b| body_has_loop(&b.body)) {
            return true;
        }
    }
    false
}

fn count_arg_ops(body: &[Instruction], counts: &mut [u32]) {
    for inst in body {
        if let Op::Arg(idx) = inst.op
            && let Some(c) = counts.get_mut(idx as usize)
        {
            *c = c.saturating_add(1);
        }
        inst.op.for_each_block(|b| count_arg_ops(&b.body, counts));
    }
}

fn function_needs_scratch(module: &Module, body: &[Instruction], types: &[Type]) -> bool {
    for inst in body {
        match &inst.op {
            Op::AtLinear(..)
            | Op::AtFiltered { .. }
            | Op::Put(..)
            | Op::Emit(..)
            | Op::Part { .. } => return true,
            Op::At(i, addr) => {
                if types[addr.0 as usize] != Type::Int || port_encoding(module, *i) == Encoding::F16
                {
                    return true;
                }
            }
            Op::Sample(i) if port_encoding(module, *i) == Encoding::F16 => return true,
            _ => {}
        }
        if inst
            .op
            .any_block(|b| function_needs_scratch(module, &b.body, types))
        {
            return true;
        }
    }
    false
}

fn collect_read_inputs(
    body: &[Instruction],
    out: &mut HashSet<u32>,
    sample_inputs: &mut HashSet<u32>,
) {
    for inst in body {
        match &inst.op {
            Op::Sample(i) => {
                out.insert(*i);
                sample_inputs.insert(*i);
            }
            Op::Part { input: i, at, .. } => {
                out.insert(*i);
                if at.is_none() {
                    sample_inputs.insert(*i);
                }
            }
            Op::At(i, _) | Op::Count(i) | Op::Size(i) => {
                out.insert(*i);
            }
            _ => {}
        }
        inst.op
            .for_each_block(|b| collect_read_inputs(&b.body, out, sample_inputs));
    }
}

fn max_call_buffers(module: &Module, body: &[Instruction]) -> (u32, u32) {
    let mut max_ret = 0u32;
    let mut max_ovf = 0u32;
    fn walk(module: &Module, body: &[Instruction], max_ret: &mut u32, max_ovf: &mut u32) {
        for inst in body {
            if let Op::Call(callee, _) = &inst.op {
                let func = &module.functions[*callee as usize];
                let ret_lanes = layout::lanes(module, func.result_type());
                if ret_lanes.len() > 1 {
                    *max_ret = (*max_ret).max(byte_size(&ret_lanes));
                }
                let mut g = 0usize;
                let mut f = 0usize;
                let mut ovf = 0u32;
                for &arg_ty in &func.args {
                    for lane in layout::lanes(module, arg_ty) {
                        if lane.is_float() {
                            if f < HELPER_ARG_XMMS.len() {
                                f += 1;
                            } else {
                                if lane.is_wide() {
                                    ovf = (ovf + 7) & !7;
                                }
                                ovf += lane.bytes();
                            }
                        } else if g < HELPER_ARG_GPRS.len() {
                            g += 1;
                        } else {
                            if lane.is_wide() {
                                ovf = (ovf + 7) & !7;
                            }
                            ovf += lane.bytes();
                        }
                    }
                }
                *max_ovf = (*max_ovf).max(ovf);
            }
            inst.op
                .for_each_block(|b| walk(module, &b.body, max_ret, max_ovf));
        }
    }
    walk(module, body, &mut max_ret, &mut max_ovf);
    (max_ret, max_ovf)
}

fn max_subscript_bytes(
    module: &Module,
    body: &[Instruction],
    types: &[Type],
    values: &[Vec<(Loc, Lane)>],
) -> u32 {
    let mut max_b = 0u32;
    fn walk(
        module: &Module,
        body: &[Instruction],
        types: &[Type],
        values: &[Vec<(Loc, Lane)>],
        max_b: &mut u32,
    ) {
        for inst in body {
            if let Op::Subscript(array, _) = &inst.op {
                let idx = array.0 as usize;
                let contiguous = values
                    .get(idx)
                    .is_some_and(|locs| is_contiguous_stack(locs).is_some());
                if !contiguous {
                    let b = byte_size(&layout::lanes(module, types[idx]));
                    *max_b = (*max_b).max(b);
                }
            }
            inst.op
                .for_each_block(|b| walk(module, &b.body, types, values, max_b));
        }
    }
    walk(module, body, types, values, &mut max_b);
    max_b
}

fn functions_use_work(module: &Module) -> Vec<bool> {
    fn body_uses_work(body: &[Instruction], fn_work: &[bool]) -> bool {
        for inst in body {
            match &inst.op {
                Op::Spend(_) | Op::Look => return true,
                Op::Call(callee, _) if fn_work.get(*callee as usize).copied().unwrap_or(false) => {
                    return true;
                }
                _ => {}
            }
            if inst.op.any_block(|b| body_uses_work(&b.body, fn_work)) {
                return true;
            }
        }
        false
    }
    let mut out = Vec::with_capacity(module.functions.len());
    for func in &module.functions {
        out.push(body_uses_work(&func.body, &out));
    }
    out
}

pub(crate) fn port_encoding(module: &Module, input: u32) -> Encoding {
    module.manifest.inputs[input as usize]
        .ty
        .schema
        .uniform_encoding()
        .unwrap_or(Encoding::Word)
}
