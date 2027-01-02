//! Full Entelechy IR -> AArch64 scalar native compiler.
//!
//! Compiles all 6 execution modes (`Map`, `Group`, `Scan`, `Reduce`, `Prefix`,
//! `Scatter`) directly to ARMv8-A machine code with zero third-party compiler
//! dependencies. Uses [`super::regalloc`] linear-scan allocation, pinned
//! hardware registers (`X19=ctx`, `X20=views`, `X21=params`, `X22=out`),
//! `SafetyFacts` check elision with out-of-line cold trap stubs, branchless
//! `ConstMatchTable` rodata LUTs, PC-relative jump tables, settled view
//! hoisting, and inline wide/narrow `Op::Put` dirty-page tracking.

use std::collections::{HashMap, HashSet};

use entelechy_abi::{Encoding, Type};
use entelechy_ir::{Function, Instruction, Mode, Module, Op, Validated};

use super::asm::{Asm, Cond, Label, Reg, VReg};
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
    count_value_uses, pure_row_inv_functions, scalar_if_is_select_safe,
};
#[cfg(target_arch = "aarch64")]
use crate::native::mem::CodeArena;
use crate::native::object::RawNativeCode;
use crate::offsets;

/// Compiled native AArch64 image for one [`Validated`] module.
#[cfg(target_arch = "aarch64")]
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

/// Per-function compilation state shared with [`super::ops`].
pub(crate) struct Fx<'a> {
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

    /// Pre-allocated stack slots (all positive byte offsets from `SP`).
    pub(crate) scratch_off: i32,
    pub(crate) call_out_off: i32,
    pub(crate) call_arg_off: i32,
    pub(crate) subscript_tmp_off: i32,

    /// Coordinates `(x_slot, y_slot, z_slot)` (SP offsets of 32-bit `u32`s)
    /// when inside `Map`, `Scan`, or `Op::Lanes`.
    pub(crate) coords: Option<CoordSlots>,
    /// Enclosing loop stack: `(carried_locs, index_loc)`.
    pub(crate) loops: Vec<(Vec<(Loc, Lane)>, Loc)>,
    /// Scan carried state & step index (used when `Op::Carried`/`Op::Index`
    /// appear outside any loop in `Kind::Scan`).
    pub(crate) scan_state: Option<(Vec<(Loc, Lane)>, Loc)>,
    /// Function argument locations (`Kind::Function`).
    pub(crate) arg_locs: Vec<Vec<(Loc, Lane)>>,
    /// Leading `Op::Arg` instruction ids bound directly from incoming argument
    /// registers into their allocated destinations at function entry.
    pub(crate) direct_args: HashSet<u32>,
    /// Settled map views per input port (SP offsets for `words, element, last_x,
    /// last_y, last_z, width, height, count, row, end, at`).
    pub(crate) settled_views: Vec<Option<SettledViewSlots>>,
    /// Light views for `Scan` / `Function` inputs (`words, count, element, changed_bits`).
    pub(crate) light_views: Vec<Option<LightViewSlots>>,
    /// Module-wide pinned hot input whose `words` pointer lives permanently in `X21`
    /// across entry and all helper functions (when `module.manifest.params.is_empty()`).
    pub(crate) pinned_hot_input: Option<u32>,

    /// Work budget tracking (`count_off, next_off, seen_off` as SP offsets).
    pub(crate) budget: Option<u32>,
    pub(crate) work_slots: Option<(i32, i32, i32)>,
    /// Group lane state (`Mode::Group { size }`).
    pub(crate) group: Option<GroupSlots>,
    /// Current lane SP offset inside `Op::Lanes`.
    pub(crate) running_lane_off: Option<i32>,

    /// Compile-time constant words of instructions (for `ConstMatchTable` & const arrays).
    pub(crate) constants: HashMap<u32, Vec<u32>>,
    /// Emitted rodata labels for constant arrays (`ValueId -> Label`).
    pub(crate) const_array_labels: HashMap<u32, Label>,
    /// Out-of-line cold failure stubs `(stub_lbl, ret_lbl, code)`.
    pub(crate) cold_stubs: Vec<(Label, Label, u32)>,
    /// Deferred read-only 32-bit word tables emitted after function epilogue.
    pub(crate) rodata_tables: Vec<(Label, Vec<u32>)>,
    /// Deferred PC-relative jump tables `(jt_label, arm_labels)`.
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

/// Stack slots (and optional pinned callee-saved registers) storing a hoisted
/// read-only view for `Kind::Map`.
#[derive(Clone, Copy)]
pub(crate) struct SettledViewSlots {
    pub(crate) words_off: i32,             // u64
    pub(crate) end_off: i32,               // u64 (used only when `needs_sample`)
    pub(crate) at_off: i32,                // u64 (used only when `needs_sample`)
    pub(crate) element_off: i32,           // u32
    pub(crate) last_x_off: i32,            // u32
    pub(crate) last_y_off: i32,            // u32
    pub(crate) last_z_off: i32,            // u32
    pub(crate) width_off: i32,             // u32
    pub(crate) height_off: i32,            // u32
    pub(crate) count_off: i32,             // u32
    pub(crate) last_elem_off: i32,         // u32 (`count - 1`)
    pub(crate) needs_sample: bool,         // true when `Op::Sample` or `Part{at:None}` uses it
    pub(crate) words_reg: Option<Reg>,     // optional pinned callee-saved GPR for `words`
    pub(crate) last_elem_reg: Option<Reg>, // optional pinned callee-saved GPR for `count - 1`
}

/// Optional 2D/3D grid bounds hoisted into a [`LightViewSlots`].
#[derive(Clone, Copy)]
pub(crate) struct LightGridSlots {
    pub(crate) width_off: i32,
    pub(crate) height_off: i32,
    pub(crate) last_x_off: i32,
    pub(crate) last_y_off: i32,
    pub(crate) last_z_off: i32,
}

/// Compact hoisted view for `Kind::Scan` / looping `Kind::Function`.
/// Only fields actually used by the function are allocated and loaded.
#[derive(Clone, Copy)]
pub(crate) struct LightViewSlots {
    pub(crate) words_off: Option<i32>,        // u64
    pub(crate) changed_bits_off: Option<i32>, // u64
    pub(crate) count_off: Option<i32>,        // u32
    pub(crate) last_elem_off: Option<i32>,    // u32 (`count - 1`)
    pub(crate) element_off: Option<i32>,      // u32
    pub(crate) grid: Option<LightGridSlots>,
    pub(crate) words_reg: Option<Reg>, // optional pinned callee-saved GPR for `words`
    pub(crate) last_elem_reg: Option<Reg>, // optional pinned callee-saved GPR for `count - 1`
    pub(crate) changed_bits_reg: Option<Reg>, // optional pinned callee-saved GPR for `changed_bits`
}

#[derive(Clone, Copy)]
pub(crate) struct GroupSlots {
    pub(crate) size: u32,
    pub(crate) work_off: i32,   // [u32; size]
    pub(crate) seen_off: i32,   // [u32; size]
    pub(crate) failed_off: i32, // [u32; size]
    pub(crate) held_off: i32,   // [u32; 3]: lane, code, element
    pub(crate) first_off: i32,  // u32: lane 0 linear element
    pub(crate) lane_off: i32,   // u32: current lane index
    pub(crate) lane_x_off: i32, // u32: lane x coordinate
    pub(crate) lane_y_off: i32, // u32: lane y coordinate
    pub(crate) lane_z_off: i32, // u32: lane z coordinate
}

/// Compiles a complete [`Validated`] module into a native AArch64 [`NativeCode`] arena.
#[cfg(target_arch = "aarch64")]
pub(crate) fn compile_module(module: &Validated) -> Result<NativeCode, String> {
    let raw = compile_module_raw(module, false)?;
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

/// Compiles a complete [`Validated`] module into raw AArch64 machine code (JIT or AOT).
pub(crate) fn compile_module_raw(module: &Validated, aot: bool) -> Result<RawNativeCode, String> {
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
    let pinned_hot_input = choose_module_pinned_input(module);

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
            pinned_hot_input,
        )?;
        // Include incoming argument registers written by `emit_call` before `BL`.
        let mut mask = stats.clobbered;
        let mut next_g = 2u8;
        let mut next_f = 0u8;
        let mut has_ovf = false;
        for &arg_ty in &func.args {
            for lane in layout::lanes(module, arg_ty) {
                if lane.is_float() {
                    if next_f < 8 {
                        mask.fprs |= 1u32 << next_f;
                        next_f += 1;
                    } else {
                        has_ovf = true;
                    }
                } else if next_g < 8 {
                    mask.gprs |= 1u32 << next_g;
                    next_g += 1;
                } else {
                    has_ovf = true;
                }
            }
        }
        if has_ovf {
            mask.gprs |= 1u32 << Reg::X8.0;
        }
        if fn_reg_return[idx] {
            if layout::lanes(module, func.result_type())[0].is_float() {
                mask.fprs |= 1u32 << VReg::V0.0;
            } else {
                mask.gprs |= 1u32 << Reg::X0.0;
            }
        }
        fn_clobbers.push(mask);
        measured.functions.push(stats.frame_bytes);
        elided_checks += stats.elided_checks;
        const_match_tables += stats.const_match_tables;
    }

    // 2. Entry point (`Map` / `Group` / `Reduce` / `Prefix` / `Scatter`, or `Scan`).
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
        pinned_hot_input,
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
            pinned_hot_input,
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
            pinned_hot_input,
        )?;
        measured.merge = stats.frame_bytes;
        elided_checks += stats.elided_checks;
        const_match_tables += stats.const_match_tables;
        Some(off)
    } else {
        None
    };

    // 5. Reject modules exceeding the thread stack frame budget before mapping code.
    if let Some(reason) = frame::refusal(module, Some(&measured)) {
        return Err(reason);
    }

    // 6. Optional 4-wide NEON SIMD entry for eligible data-parallel modes
    //    (`Map`, `Reduce`, `Prefix`, and non-`emit` `Scatter`).
    let (entry_simd_off, simd_outcome) = if matches!(
        module.manifest.mode,
        Mode::Map | Mode::Reduce | Mode::Prefix { .. } | Mode::Scatter { .. }
    ) {
        simd::compile_simd_into(&mut asm, module, &safety)
    } else {
        (None, simd::NativeSimdOutcome::not_map())
    };
    if let Some(extra_elided) = simd_outcome.elided_checks_extra {
        let _ = extra_elided;
    }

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
    pinned_hot_input: Option<u32>,
) -> Result<FnStats, String> {
    let slots = function.slot_count();
    let mut types = vec![Type::Float; slots];
    collect_types(&function.body, &mut types);

    // Pre-scan input port access weights & exact per-field needs so we never
    // waste prologue loads/stores on unused view fields and can pin hot views
    // into spare callee-saved GPRs without stealing registers from `regalloc`.
    let n_inputs = module.manifest.inputs.len();
    let mut input_weights = vec![0u32; n_inputs];
    let mut put_weights = vec![0u32; n_inputs];
    let mut sample_inputs = HashSet::new();
    let mut float_at_inputs = HashSet::new();
    let mut count_inputs = HashSet::new();
    let mut int_at_inputs = HashSet::new();
    collect_weighted_input_accesses(
        &function.body,
        &types,
        0,
        &mut input_weights,
        &mut put_weights,
        &mut sample_inputs,
        &mut float_at_inputs,
        &mut count_inputs,
        &mut int_at_inputs,
    );
    let is_group_map = matches!(
        (kind, module.manifest.mode),
        (FnKind::Map, Mode::Group { .. })
    );
    let has_loop = body_has_loop(&function.body);

    let free_x21 = module.manifest.params.is_empty() && pinned_hot_input.is_none();
    let free_x22 = matches!(kind, FnKind::Function(idx) if fn_reg_return[idx]);
    let mut plan = regalloc::allocate(
        module,
        function,
        0,
        row_inv,
        fn_clobbers,
        free_x21,
        free_x22,
    );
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

    // Scratch buffer for C-ABI helper calls (`at_linear`, `at_filtered`, `put`, `emit`, `F16`).
    let scratch_off =
        if !matches!(kind, FnKind::Function(_)) || function_needs_scratch(module, &function.body) {
            alloc_slot((max_stride as u32 * 4).max(16), 8)
        } else {
            0
        };

    // Call output & overflow-arg buffers sized to the largest callee called in this function.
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

    // Temp buffer for `Op::Subscript` when an array is not already contiguous on stack.
    let max_sub_bytes = max_subscript_bytes(module, &function.body, &types, &plan.values);
    let subscript_tmp_off = if max_sub_bytes > 0 {
        alloc_slot(max_sub_bytes, 8)
    } else {
        scratch_off
    };

    // Work budget slots.
    let budget = module.counts_work().then_some(module.manifest.budget);
    let work_slots = budget.map(|_| {
        let c = alloc_slot(4, 4);
        let n = alloc_slot(4, 4);
        let s = alloc_slot(4, 4);
        (c, n, s)
    });

    // Coordinates & loop variables for Map / Scan / Group.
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

    // Collect already-unused callee-saved GPRs left over by `regalloc` for
    // pinning hot view pointers in `Map`, `Scan`, and looping helper functions
    // (where 1 prologue save/restore is amortized over the loop, with zero spills!).
    let mut free_pin_regs: Vec<Reg> = Vec::new();
    if (matches!(kind, FnKind::Map | FnKind::Scan) && !is_group_map)
        || (matches!(kind, FnKind::Function(_)) && has_loop)
    {
        for &r in regalloc::CALLEE_GPRS.iter().rev() {
            if !plan.used_callee_gprs.contains(&r) {
                free_pin_regs.push(r);
            }
        }
        if free_x21 && !plan.used_callee_gprs.contains(&Reg::X21) {
            free_pin_regs.push(Reg::X21);
        }
        if free_x22 && !plan.used_callee_gprs.contains(&Reg::X22) {
            free_pin_regs.push(Reg::X22);
        }
    }
    let mut pinned_view_regs: Vec<Reg> = Vec::new();

    // Rank inputs by descending weighted access count for register pinning.
    let mut ranked_inputs: Vec<usize> = (0..n_inputs).filter(|&i| input_weights[i] > 0).collect();
    ranked_inputs.sort_by(|&a, &b| input_weights[b].cmp(&input_weights[a]).then(a.cmp(&b)));

    // Settled views for Map (non-group) inputs that are read in the entry body.
    let mut settled_views = vec![None; n_inputs];
    if kind == FnKind::Map && group_size.is_none() {
        let mut read_inputs = HashSet::new();
        collect_read_inputs(&function.body, &mut read_inputs);
        for (i, slot) in settled_views.iter_mut().enumerate() {
            if read_inputs.contains(&(i as u32)) {
                let needs_sample = sample_inputs.contains(&(i as u32));
                let words_off = alloc_slot(8, 8);
                let end_off = if needs_sample { alloc_slot(8, 8) } else { 0 };
                let at_off = if needs_sample { alloc_slot(8, 8) } else { 0 };
                let element_off = alloc_slot(4, 4);
                let last_x_off = alloc_slot(4, 4);
                let last_y_off = alloc_slot(4, 4);
                let last_z_off = alloc_slot(4, 4);
                let width_off = alloc_slot(4, 4);
                let height_off = alloc_slot(4, 4);
                let count_off = alloc_slot(4, 4);
                let last_elem_off = alloc_slot(4, 4);
                *slot = Some(SettledViewSlots {
                    words_off,
                    end_off,
                    at_off,
                    element_off,
                    last_x_off,
                    last_y_off,
                    last_z_off,
                    width_off,
                    height_off,
                    count_off,
                    last_elem_off,
                    needs_sample,
                    words_reg: None,
                    last_elem_reg: None,
                });
            }
        }
        // Pin hottest `words` pointers first (skipping `pinned_hot_input`, already in `X21`),
        // then hottest `last_elem` bounds into any remaining free callee-saved GPRs.
        for &i in &ranked_inputs {
            if pinned_hot_input == Some(i as u32) {
                continue;
            }
            if input_weights[i] >= 2
                && let Some(sv) = settled_views[i].as_mut()
                && let Some(r) = free_pin_regs.pop()
            {
                sv.words_reg = Some(r);
                pinned_view_regs.push(r);
            }
        }
        for &i in &ranked_inputs {
            if input_weights[i] >= 4
                && let Some(sv) = settled_views[i].as_mut()
                && let Some(r) = free_pin_regs.pop()
            {
                sv.last_elem_reg = Some(r);
                pinned_view_regs.push(r);
            }
        }
    }

    // Light views for Scan & looping/multi-access Function inputs.
    // Only allocate & hoist fields actually referenced by this function.
    let mut light_views = vec![None; n_inputs];
    if matches!(kind, FnKind::Scan | FnKind::Function(_)) {
        let hoist_all = kind == FnKind::Scan || has_loop;
        for (i, slot) in light_views.iter_mut().enumerate() {
            if input_weights[i] > 0 && (hoist_all || input_weights[i] >= 3) {
                let port = &module.manifest.inputs[i];
                let static_pow2 = port
                    .ty
                    .schema
                    .uniform_encoding()
                    .map(|enc| (port.ty.schema.value_words() * enc.bytes()) as u32)
                    .is_some_and(|b| b.is_power_of_two() && b <= 16);
                let is_mem = module.manifest.memories.contains(&port.name);
                let needs_words = pinned_hot_input != Some(i as u32)
                    && (int_at_inputs.contains(&(i as u32))
                        || float_at_inputs.contains(&(i as u32))
                        || sample_inputs.contains(&(i as u32))
                        || put_weights[i] > 0);
                let needs_changed = is_mem && put_weights[i] > 0;
                let needs_count = count_inputs.contains(&(i as u32));
                let needs_last_elem = int_at_inputs.contains(&(i as u32)) || put_weights[i] > 0;
                let needs_elem = !static_pow2
                    && (int_at_inputs.contains(&(i as u32))
                        || float_at_inputs.contains(&(i as u32))
                        || sample_inputs.contains(&(i as u32))
                        || put_weights[i] > 0);
                let needs_grid = float_at_inputs.contains(&(i as u32));
                if !(needs_words
                    || needs_changed
                    || needs_count
                    || needs_last_elem
                    || needs_elem
                    || needs_grid)
                {
                    continue;
                }
                let words_off = needs_words.then(|| alloc_slot(8, 8));
                let changed_bits_off = needs_changed.then(|| alloc_slot(8, 8));
                let count_off = needs_count.then(|| alloc_slot(4, 4));
                let last_elem_off = needs_last_elem.then(|| alloc_slot(4, 4));
                let element_off = needs_elem.then(|| alloc_slot(4, 4));
                let grid = needs_grid.then(|| LightGridSlots {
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
                    words_reg: None,
                    last_elem_reg: None,
                    changed_bits_reg: None,
                });
            }
        }
        // Pin hottest non-X21 `words`, `last_elem`, and `changed_bits` into unused callee GPRs.
        for &i in &ranked_inputs {
            if pinned_hot_input == Some(i as u32) {
                continue;
            }
            if input_weights[i] >= 2
                && let Some(lv) = light_views[i].as_mut()
                && lv.words_off.is_some()
                && let Some(r) = free_pin_regs.pop()
            {
                lv.words_reg = Some(r);
                pinned_view_regs.push(r);
            }
        }
        for &i in &ranked_inputs {
            if input_weights[i] >= 4
                && let Some(lv) = light_views[i].as_mut()
                && lv.last_elem_off.is_some()
                && let Some(r) = free_pin_regs.pop()
            {
                lv.last_elem_reg = Some(r);
                pinned_view_regs.push(r);
            }
        }
        for &i in &ranked_inputs {
            if put_weights[i] >= 4
                && let Some(lv) = light_views[i].as_mut()
                && lv.changed_bits_off.is_some()
                && let Some(r) = free_pin_regs.pop()
            {
                lv.changed_bits_reg = Some(r);
                pinned_view_regs.push(r);
            }
        }
    }

    // Incoming argument slots for `Kind::Function` & `Kind::Merge`.
    // For `Kind::Function`, register-passed arguments whose sole `Op::Arg(i)`
    // sits in the leading `Op::Arg` prefix bind directly from `X2..X7`/`V0..V7`
    // into their allocated destinations without touching the stack.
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
            let mut next_g = 2u8;
            let mut next_f = 0u8;
            for (arg_idx, &arg_ty) in function.args.iter().enumerate() {
                let lanes = layout::lanes(module, arg_ty);
                let mut all_in_regs = true;
                for &lane in &lanes {
                    if lane.is_float() {
                        if next_f < 8 {
                            next_f += 1;
                        } else {
                            all_in_regs = false;
                        }
                    } else if next_g < 8 {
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

    // Compute exact callee-saved register area & total 16-byte-aligned frame size.
    // Internal helper functions inherit pinned `X19=ctx`, `X20=views`, `X21=params`
    // directly from callers, only touch `X22` on multi-word returns, and skip
    // saving `FP/LR` completely when leaf (`!plan.has_calls`). When `free_x21` is
    // true (no params in module), `X21` is reclaimed as an ordinary callee-saved GPR.
    let mut saved_gprs: Vec<Reg> = match kind {
        FnKind::Function(fn_idx) => {
            if fn_reg_return[fn_idx] {
                Vec::new()
            } else {
                vec![Reg::X22]
            }
        }
        _ => {
            if free_x21 {
                vec![Reg::X19, Reg::X20, Reg::X22]
            } else {
                vec![Reg::X19, Reg::X20, Reg::X21, Reg::X22]
            }
        }
    };
    for &r in &plan.used_callee_gprs {
        if !saved_gprs.contains(&r) {
            saved_gprs.push(r);
        }
    }
    for &r in &pinned_view_regs {
        if !saved_gprs.contains(&r) {
            saved_gprs.push(r);
        }
    }
    let saved_fprs: Vec<VReg> = plan.used_callee_fprs.clone();
    let save_fp_lr = !matches!(kind, FnKind::Function(_)) || plan.has_calls;

    let gpr_save_bytes = (saved_gprs.len().div_ceil(2) * 16) as u32;
    let fpr_save_bytes = (saved_fprs.len().div_ceil(2) * 16) as u32;
    let save_base = (local_cursor + 15) & !15;
    let fp_lr_off = save_base + gpr_save_bytes + fpr_save_bytes;
    let frame_size = if save_fp_lr {
        (fp_lr_off + 16 + 15) & !15
    } else if local_cursor == 0 && saved_gprs.is_empty() && saved_fprs.is_empty() {
        0
    } else {
        (fp_lr_off + 15) & !15
    };
    plan.local_bytes = local_cursor;

    // -------------------------------------------------------------------------
    // Function Prologue (with inline 4 KiB stack probe when frame_size > 4096)
    // -------------------------------------------------------------------------
    emit_prologue(
        asm,
        frame_size,
        save_fp_lr,
        fp_lr_off,
        save_base,
        &saved_gprs,
        &saved_fprs,
    );

    // Pin invariants for C-ABI entry points (`Function` inherits X19..X21 from caller).
    if !matches!(kind, FnKind::Function(_)) {
        asm.mov(true, Reg::X19, Reg::X0);
        asm.ldr(true, Reg::X20, Reg::X19, offsets::VIEWS);
        if let Some(hot_i) = pinned_hot_input {
            let off = (hot_i as i64) * offsets::VIEW_SIZE;
            asm.add_signed_imm(true, Reg::X16, Reg::X20, off, Reg::X17);
            asm.ldr(true, Reg::X21, Reg::X16, offsets::VIEW_WORDS);
        } else if !free_x21 {
            asm.ldr(true, Reg::X21, Reg::X19, offsets::PARAMS);
        }
    }

    let epilogue = asm.label();

    let mut constants = HashMap::new();
    collect_constants(module, &function.body, &types, &mut constants);

    let mut fx = Fx {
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
        pinned_hot_input,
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

    // Dispatch by function kind.
    match kind {
        FnKind::Map => {
            let (x0_off, x_off, y_off, z_off, count_off, taken_off) = map_slots.unwrap();
            fx.emit_map_entry(
                function, x0_off, x_off, y_off, z_off, count_off, taken_off, row_inv,
            );
        }
        FnKind::Scan => {
            let (idx_off, zero_off, carried_locs) = scan_slots.unwrap();
            // Signature: (ctx: X0, index: W1, carried_ptr: X2, out_ptr: X3)
            fx.asm.mov(true, Reg::X22, Reg::X3);
            fx.asm.str(false, Reg::X1, Reg::SP, idx_off);
            fx.asm.str(false, Reg::XZR, Reg::SP, zero_off);
            // Load carried words from `[X2]`.
            let mut src_off = 0i32;
            for &(loc, lane) in &carried_locs {
                let Loc::Stack(dst_off) = loc else {
                    unreachable!();
                };
                if lane.is_wide() {
                    fx.asm.ldr(true, Reg::X4, Reg::X2, src_off);
                    fx.asm.str(true, Reg::X4, Reg::SP, dst_off);
                    src_off += 8;
                } else {
                    fx.asm.ldr(false, Reg::X4, Reg::X2, src_off);
                    fx.asm.str(false, Reg::X4, Reg::SP, dst_off);
                    src_off += 4;
                }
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
            fx.store_results_to_out(&function.results, Reg::X22);
        }
        FnKind::Init => {
            // Signature: (ctx: X0, out_ptr: X1)
            fx.asm.mov(true, Reg::X22, Reg::X1);
            fx.load_work_from_ctx();
            fx.emit_block(&function.body);
            fx.store_work_to_ctx();
            fx.store_results_to_out(&function.results, Reg::X22);
        }
        FnKind::Merge => {
            // Signature: (ctx: X0, a_ptr: X1, b_ptr: X2, out_ptr: X3)
            fx.asm.mov(true, Reg::X22, Reg::X3);
            let ptrs = [Reg::X1, Reg::X2];
            for (arg_idx, ptr_reg) in ptrs.into_iter().enumerate() {
                let mut src_off = 0i32;
                let locs = fx.arg_locs[arg_idx].clone();
                for (loc, lane) in locs {
                    let Loc::Stack(dst_off) = loc else {
                        unreachable!();
                    };
                    if lane.is_wide() {
                        fx.asm.ldr(true, Reg::X4, ptr_reg, src_off);
                        fx.asm.str(true, Reg::X4, Reg::SP, dst_off);
                        src_off += 8;
                    } else {
                        fx.asm.ldr(false, Reg::X4, ptr_reg, src_off);
                        fx.asm.str(false, Reg::X4, Reg::SP, dst_off);
                        src_off += 4;
                    }
                }
            }
            fx.load_work_from_ctx();
            fx.emit_block(&function.body);
            fx.store_work_to_ctx();
            fx.store_results_to_out(&function.results, Reg::X22);
        }
        FnKind::Function(fn_idx) => {
            // Private helper calling convention:
            // X19..X21 = ctx/views/params (inherited from caller),
            // X1 = out_ptr (when multi-word return),
            // X2..X7 = first 6 int/long arg lanes, V0..V7 = first 8 float/double arg lanes,
            // X8 = pointer to overflow arg lanes (if any).
            // Read overflow args from `X8` (via `X0`) BEFORE `emit_parallel_moves` can
            // write `X8` as an allocatable caller-saved destination!
            if !fx.fn_reg_return[fn_idx] {
                fx.asm.mov(true, Reg::X22, Reg::X1);
            }
            let mut next_gpr = 2u8;
            let mut next_fpr = 0u8;
            let mut ovf_off = 0i32;
            let mut gpr_moves: Vec<(Loc, Loc, Lane)> = Vec::new();
            let mut fpr_moves: Vec<(Loc, Loc, Lane)> = Vec::new();
            let all_args = fx.arg_locs.clone();
            for (arg_idx, &arg_ty) in function.args.iter().enumerate() {
                let target_locs = if let Some(inst_id) = direct_arg_id[arg_idx] {
                    fx.plan.values[inst_id as usize].clone()
                } else {
                    all_args[arg_idx].clone()
                };
                let _ = arg_ty;
                for &(dst_loc, lane) in &target_locs {
                    if lane.is_float() {
                        if next_fpr < 8 {
                            fpr_moves.push((dst_loc, Loc::Fpr(VReg(next_fpr)), lane));
                            next_fpr += 1;
                        } else {
                            let Loc::Stack(dst_off) = dst_loc else {
                                unreachable!("overflow arg uses stack arg_locs");
                            };
                            if lane.is_wide() {
                                ovf_off = (ovf_off + 7) & !7;
                                fx.asm.ldr_fp(true, VReg::V28, Reg::X8, ovf_off);
                                fx.asm.str_fp(true, VReg::V28, Reg::SP, dst_off);
                                ovf_off += 8;
                            } else {
                                fx.asm.ldr_fp(false, VReg::V28, Reg::X8, ovf_off);
                                fx.asm.str_fp(false, VReg::V28, Reg::SP, dst_off);
                                ovf_off += 4;
                            }
                        }
                    } else if next_gpr < 8 {
                        gpr_moves.push((dst_loc, Loc::Gpr(Reg(next_gpr)), lane));
                        next_gpr += 1;
                    } else {
                        let Loc::Stack(dst_off) = dst_loc else {
                            unreachable!("overflow arg uses stack arg_locs");
                        };
                        if lane.is_wide() {
                            ovf_off = (ovf_off + 7) & !7;
                            fx.asm.ldr(true, Reg::X0, Reg::X8, ovf_off);
                            fx.asm.str(true, Reg::X0, Reg::SP, dst_off);
                            ovf_off += 8;
                        } else {
                            fx.asm.ldr(false, Reg::X0, Reg::X8, ovf_off);
                            fx.asm.str(false, Reg::X0, Reg::SP, dst_off);
                            ovf_off += 4;
                        }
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
                    load_fpr(fx.asm, VReg::V0, loc, lane);
                } else {
                    load_gpr(fx.asm, Reg::X0, loc, lane);
                }
            } else {
                fx.store_results_to_out(&function.results, Reg::X22);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Epilogue & Out-of-Line Cold Stubs + Rodata / Jump Tables
    // -------------------------------------------------------------------------
    fx.asm.bind(fx.epilogue);
    emit_epilogue(
        fx.asm,
        frame_size,
        save_fp_lr,
        fp_lr_off,
        save_base,
        &saved_gprs,
        &saved_fprs,
    );

    // Emit cold failure stubs.
    let stubs = std::mem::take(&mut fx.cold_stubs);
    for (stub_lbl, ret_lbl, code) in stubs {
        fx.asm.bind(stub_lbl);
        fx.asm.ldr(false, Reg::X16, Reg::X19, offsets::ERROR);
        fx.asm.cbnz(false, Reg::X16, ret_lbl);
        fx.asm.mov_imm32(Reg::X16, code);
        fx.asm.str(false, Reg::X16, Reg::X19, offsets::ERROR);
        fx.asm.b(ret_lbl);
    }

    // Emit 8-byte-aligned read-only word tables (constant arrays & ConstMatchTable LUTs).
    let tables = std::mem::take(&mut fx.rodata_tables);
    for (lbl, words) in tables {
        fx.asm.align(8);
        fx.asm.bind(lbl);
        for w in words {
            fx.asm.emit_u32(w);
        }
    }

    // Emit 4-byte-aligned PC-relative jump tables (`Rel32` offsets from `jt_lbl`).
    let jts = std::mem::take(&mut fx.jump_tables);
    for (jt_lbl, targets) in jts {
        fx.asm.align(4);
        fx.asm.bind(jt_lbl);
        for target in targets {
            fx.asm.emit_rel32(jt_lbl, target);
        }
    }

    let clobbered = fx.plan.clobbered;
    Ok(FnStats {
        frame_bytes: frame_size as usize,
        elided_checks: fx.elided_checks,
        const_match_tables: fx.const_match_tables,
        clobbered,
    })
}

fn emit_prologue(
    asm: &mut Asm,
    frame_size: u32,
    save_fp_lr: bool,
    fp_lr_off: u32,
    save_base: u32,
    saved_gprs: &[Reg],
    saved_fprs: &[VReg],
) {
    if frame_size == 0 {
        return;
    }
    if frame_size <= 4096 {
        asm.add_signed_imm(true, Reg::SP, Reg::SP, -(frame_size as i64), Reg::X16);
    } else {
        // Inline 4 KiB page-touching stack probe.
        let mut remaining = frame_size;
        if remaining >= 16384 {
            let pages = remaining / 4096;
            let rem = remaining % 4096;
            asm.mov_imm32(Reg::X16, pages);
            let probe = asm.label();
            asm.bind(probe);
            asm.sub_imm_lsl12(true, Reg::SP, Reg::SP, 1); // SP -= 4096
            asm.str(true, Reg::XZR, Reg::SP, 0);
            asm.sub_imm(false, Reg::X16, Reg::X16, 1);
            asm.cbnz(false, Reg::X16, probe);
            if rem > 0 {
                asm.add_signed_imm(true, Reg::SP, Reg::SP, -(rem as i64), Reg::X16);
            }
        } else {
            while remaining > 4096 {
                asm.sub_imm_lsl12(true, Reg::SP, Reg::SP, 1);
                asm.str(true, Reg::XZR, Reg::SP, 0);
                remaining -= 4096;
            }
            if remaining > 0 {
                asm.add_signed_imm(true, Reg::SP, Reg::SP, -(remaining as i64), Reg::X16);
            }
        }
    }

    // Save FP, LR and link frame pointer chain (skipped for leaf helpers).
    if save_fp_lr {
        if fp_lr_off <= 504 {
            asm.stp_x(Reg::FP, Reg::LR, Reg::SP, fp_lr_off as i32);
            asm.add_signed_imm(true, Reg::FP, Reg::SP, i64::from(fp_lr_off), Reg::X16);
        } else {
            asm.add_signed_imm(true, Reg::X17, Reg::SP, i64::from(fp_lr_off), Reg::X16);
            asm.stp_x(Reg::FP, Reg::LR, Reg::X17, 0);
            asm.mov(true, Reg::FP, Reg::X17);
        }
    }

    // Save callee-saved GPRs in pairs.
    let mut off = save_base as i32;
    for pair in saved_gprs.chunks(2) {
        if off <= 504 {
            if pair.len() == 2 {
                asm.stp_x(pair[0], pair[1], Reg::SP, off);
            } else {
                asm.str(true, pair[0], Reg::SP, off);
            }
        } else {
            asm.str(true, pair[0], Reg::SP, off);
            if pair.len() == 2 {
                asm.str(true, pair[1], Reg::SP, off + 8);
            }
        }
        off += 16;
    }

    // Save callee-saved FPRs (`D8..D15`) in pairs.
    for pair in saved_fprs.chunks(2) {
        if off <= 504 {
            if pair.len() == 2 {
                asm.stp_d(pair[0], pair[1], Reg::SP, off);
            } else {
                asm.str_fp(true, pair[0], Reg::SP, off);
            }
        } else {
            asm.str_fp(true, pair[0], Reg::SP, off);
            if pair.len() == 2 {
                asm.str_fp(true, pair[1], Reg::SP, off + 8);
            }
        }
        off += 16;
    }
}

fn emit_epilogue(
    asm: &mut Asm,
    frame_size: u32,
    save_fp_lr: bool,
    fp_lr_off: u32,
    save_base: u32,
    saved_gprs: &[Reg],
    saved_fprs: &[VReg],
) {
    if frame_size == 0 {
        asm.ret();
        return;
    }
    let mut off = save_base as i32;
    for pair in saved_gprs.chunks(2) {
        if off <= 504 {
            if pair.len() == 2 {
                asm.ldp_x(pair[0], pair[1], Reg::SP, off);
            } else {
                asm.ldr(true, pair[0], Reg::SP, off);
            }
        } else {
            asm.ldr(true, pair[0], Reg::SP, off);
            if pair.len() == 2 {
                asm.ldr(true, pair[1], Reg::SP, off + 8);
            }
        }
        off += 16;
    }
    for pair in saved_fprs.chunks(2) {
        if off <= 504 {
            if pair.len() == 2 {
                asm.ldp_d(pair[0], pair[1], Reg::SP, off);
            } else {
                asm.ldr_fp(true, pair[0], Reg::SP, off);
            }
        } else {
            asm.ldr_fp(true, pair[0], Reg::SP, off);
            if pair.len() == 2 {
                asm.ldr_fp(true, pair[1], Reg::SP, off + 8);
            }
        }
        off += 16;
    }
    if save_fp_lr {
        if fp_lr_off <= 504 {
            asm.ldp_x(Reg::FP, Reg::LR, Reg::SP, fp_lr_off as i32);
        } else {
            asm.add_signed_imm(true, Reg::X17, Reg::SP, i64::from(fp_lr_off), Reg::X16);
            asm.ldp_x(Reg::FP, Reg::LR, Reg::X17, 0);
        }
    }
    asm.add_signed_imm(true, Reg::SP, Reg::SP, i64::from(frame_size), Reg::X16);
    asm.ret();
}

impl<'a> Fx<'a> {
    /// Emits `Kind::Map` / `Mode::Group` entry loop:
    /// `(ctx: X0, x0: W1, y: W2, z: W3, count: W4, out0: X5)`.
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
        // Early return if `count == 0`.
        self.asm.cbz(false, Reg::X4, self.epilogue);

        self.asm.mov(true, Reg::X22, Reg::X5); // out_ptr
        self.asm.str(false, Reg::X1, Reg::SP, x0_off);
        self.asm.str(false, Reg::X2, Reg::SP, y_off);
        self.asm.str(false, Reg::X3, Reg::SP, z_off);
        self.asm.str(false, Reg::X4, Reg::SP, count_off);
        self.asm.str(false, Reg::XZR, Reg::SP, taken_off);

        let is_group = self.group.is_some();
        if is_group || self.work_slots.is_some() {
            self.may_fail = true;
        }

        // Hoist settled views before the element loop (non-group maps).
        if !is_group {
            self.settle_map_views(Reg::X1, Reg::X2, Reg::X3);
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
                    self.asm.ldr(false, Reg::X0, Reg::SP, src_off);
                    if is_int {
                        store_gpr(self.asm, d_loc, Reg::X0, d_lane);
                    } else {
                        self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                        regalloc::store_fpr(self.asm, d_loc, VReg::V28, d_lane);
                    }
                } else {
                    self.emit_inst(inst);
                }
            }
        }

        let loop_hdr = self.asm.label();
        self.asm.bind(loop_hdr);

        // x = x0 + taken
        self.asm.ldr(false, Reg::X0, Reg::SP, x0_off);
        self.asm.ldr(false, Reg::X1, Reg::SP, taken_off);
        self.asm.add(false, Reg::X0, Reg::X0, Reg::X1);
        self.asm.str(false, Reg::X0, Reg::SP, x_off);

        // Reset per-element work budget.
        if self.budget.is_some() {
            self.asm.mov_imm32(Reg::X0, 0);
            self.asm.mov_imm32(Reg::X1, 0);
            self.set_work_count_from(Reg::X0, Reg::X1);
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

        // Store output words into `[X22]` and compute element byte stride.
        let out_bytes = self.store_results_to_out(&function.results, Reg::X22);

        // Hand partial work block to `ctx.left`.
        if let Some(group) = self.group {
            self.emit_settle_lanes(group);
        } else if let Some((count_slot, _, _)) = self.work_slots {
            self.asm.ldr(false, Reg::X0, Reg::SP, count_slot);
            self.asm.and_low_bits(
                false,
                Reg::X0,
                Reg::X0,
                entelechy_ir::WORK_BLOCK.trailing_zeros(),
            );
            self.asm.uxtw(Reg::X0, Reg::X0);
            self.asm.ldr(true, Reg::X1, Reg::X19, offsets::LEFT);
            self.asm.add(true, Reg::X1, Reg::X1, Reg::X0);
            self.asm.str(true, Reg::X1, Reg::X19, offsets::LEFT);
        }

        // Check `ctx.error` if body may fail.
        if self.may_fail {
            let ok_lbl = self.asm.label();
            self.asm.ldr(false, Reg::X0, Reg::X19, offsets::ERROR);
            self.asm.cbz(false, Reg::X0, ok_lbl);
            if !is_group {
                self.asm.ldr(false, Reg::X1, Reg::SP, x_off);
                self.asm.str(false, Reg::X1, Reg::X19, offsets::ERROR_AT);
            }
            self.asm.b(self.epilogue);
            self.asm.bind(ok_lbl);
        }

        // Step `out_ptr += out_bytes`, `taken += 1`, and step every settled view's `at` pointer.
        if out_bytes > 0 {
            self.asm
                .add_signed_imm(true, Reg::X22, Reg::X22, i64::from(out_bytes), Reg::X16);
        }
        for v in self.settled_views.iter().flatten() {
            if !v.needs_sample {
                continue;
            }
            self.asm.ldr(true, Reg::X0, Reg::SP, v.at_off);
            self.asm.ldr(false, Reg::X1, Reg::SP, v.element_off);
            self.asm.add_uxtw(Reg::X0, Reg::X0, Reg::X1);
            self.asm.ldr(true, Reg::X2, Reg::SP, v.end_off);
            self.asm.cmp(true, Reg::X0, Reg::X2);
            self.asm.csel(true, Reg::X0, Reg::X0, Reg::X2, Cond::Lo);
            self.asm.str(true, Reg::X0, Reg::SP, v.at_off);
        }
        self.asm.ldr(false, Reg::X0, Reg::SP, taken_off);
        self.asm.add_imm(false, Reg::X0, Reg::X0, 1);
        self.asm.str(false, Reg::X0, Reg::SP, taken_off);
        self.asm.ldr(false, Reg::X1, Reg::SP, count_off);
        self.asm.cmp(false, Reg::X0, Reg::X1);
        self.asm.b_cond(Cond::Lo, loop_hdr);
    }

    fn settle_map_views(&mut self, x0_reg: Reg, y_reg: Reg, z_reg: Reg) {
        let views = self.settled_views.clone();
        for (input, slot) in views.iter().enumerate() {
            let Some(v) = slot else { continue };
            // vp = X20 + input * VIEW_SIZE
            let view_byte_off = (input as i64) * offsets::VIEW_SIZE;
            self.asm
                .add_signed_imm(true, Reg::X6, Reg::X20, view_byte_off, Reg::X16);
            self.asm.ldr(true, Reg::X7, Reg::X6, offsets::VIEW_WORDS);
            self.asm.ldr(false, Reg::X8, Reg::X6, offsets::VIEW_BYTES);
            self.asm.ldr(false, Reg::X9, Reg::X6, offsets::VIEW_WIDTH);
            self.asm.ldr(false, Reg::X10, Reg::X6, offsets::VIEW_HEIGHT);
            self.asm.ldr(false, Reg::X11, Reg::X6, offsets::VIEW_DEPTH);
            self.asm.ldr(false, Reg::X12, Reg::X6, offsets::VIEW_COUNT);

            if let Some(wr) = v.words_reg {
                self.asm.mov(true, wr, Reg::X7);
            } else {
                self.asm.str(true, Reg::X7, Reg::SP, v.words_off);
            }
            self.asm.str(false, Reg::X8, Reg::SP, v.element_off);
            self.asm.str(false, Reg::X9, Reg::SP, v.width_off);
            self.asm.str(false, Reg::X10, Reg::SP, v.height_off);
            self.asm.str(false, Reg::X12, Reg::SP, v.count_off);
            if let Some(lr) = v.last_elem_reg {
                self.asm.sub_imm(false, lr, Reg::X12, 1);
            } else {
                self.asm.sub_imm(false, Reg::X12, Reg::X12, 1);
                self.asm.str(false, Reg::X12, Reg::SP, v.last_elem_off);
            }

            // last_x = width - 1, last_y = height - 1, last_z = depth - 1
            self.asm.sub_imm(false, Reg::X13, Reg::X9, 1);
            self.asm.sub_imm(false, Reg::X14, Reg::X10, 1);
            self.asm.sub_imm(false, Reg::X15, Reg::X11, 1);
            self.asm.str(false, Reg::X13, Reg::SP, v.last_x_off);
            self.asm.str(false, Reg::X14, Reg::SP, v.last_y_off);
            self.asm.str(false, Reg::X15, Reg::SP, v.last_z_off);

            if v.needs_sample {
                // cz = umin(z, last_z), cy = umin(y, last_y)
                self.asm.cmp(false, z_reg, Reg::X15);
                self.asm.csel(false, Reg::X15, z_reg, Reg::X15, Cond::Lo);
                self.asm.cmp(false, y_reg, Reg::X14);
                self.asm.csel(false, Reg::X14, y_reg, Reg::X14, Cond::Lo);

                // row = (cz * height + cy) * width
                self.asm.madd(false, Reg::X14, Reg::X15, Reg::X10, Reg::X14);
                self.asm.mul(false, Reg::X14, Reg::X14, Reg::X9);

                // end_ptr = words + u64((row + last_x) * element_bytes)
                self.asm.add(false, Reg::X15, Reg::X14, Reg::X13);
                self.asm.umull(Reg::X15, Reg::X15, Reg::X8);
                self.asm.add(true, Reg::X15, Reg::X7, Reg::X15);
                self.asm.str(true, Reg::X15, Reg::SP, v.end_off);

                // at_ptr = words + u64((row + umin(x0, last_x)) * element_bytes)
                self.asm.cmp(false, x0_reg, Reg::X13);
                self.asm.csel(false, Reg::X13, x0_reg, Reg::X13, Cond::Lo);
                self.asm.add(false, Reg::X13, Reg::X14, Reg::X13);
                self.asm.umull(Reg::X13, Reg::X13, Reg::X8);
                self.asm.add(true, Reg::X13, Reg::X7, Reg::X13);
                self.asm.str(true, Reg::X13, Reg::SP, v.at_off);
            }
        }
    }

    fn load_light_views(&mut self) {
        let views = self.light_views.clone();
        for (input, slot) in views.iter().enumerate() {
            let Some(v) = slot else { continue };
            let view_byte_off = (input as i64) * offsets::VIEW_SIZE;
            // Use only non-allocatable scratch GPRs `X0..X4` so direct-bound
            // `Op::Arg` values in `X10..X15` / `X23..X28` are never clobbered.
            self.asm
                .add_signed_imm(true, Reg::X0, Reg::X20, view_byte_off, Reg::X16);
            if let Some(wr) = v.words_reg {
                self.asm.ldr(true, wr, Reg::X0, offsets::VIEW_WORDS);
            } else if let Some(off) = v.words_off {
                self.asm.ldr(true, Reg::X1, Reg::X0, offsets::VIEW_WORDS);
                self.asm.str(true, Reg::X1, Reg::SP, off);
            }
            if let Some(cr) = v.changed_bits_reg {
                self.asm.ldr(true, cr, Reg::X0, offsets::VIEW_CHANGED_BITS);
            } else if let Some(off) = v.changed_bits_off {
                self.asm
                    .ldr(true, Reg::X2, Reg::X0, offsets::VIEW_CHANGED_BITS);
                self.asm.str(true, Reg::X2, Reg::SP, off);
            }
            if v.count_off.is_some() || v.last_elem_off.is_some() || v.last_elem_reg.is_some() {
                self.asm.ldr(false, Reg::X3, Reg::X0, offsets::VIEW_COUNT);
                if let Some(off) = v.count_off {
                    self.asm.str(false, Reg::X3, Reg::SP, off);
                }
                if let Some(lr) = v.last_elem_reg {
                    self.asm.sub_imm(false, lr, Reg::X3, 1);
                } else if let Some(off) = v.last_elem_off {
                    self.asm.sub_imm(false, Reg::X3, Reg::X3, 1);
                    self.asm.str(false, Reg::X3, Reg::SP, off);
                }
            }
            if let Some(off) = v.element_off {
                self.asm.ldr(false, Reg::X4, Reg::X0, offsets::VIEW_BYTES);
                self.asm.str(false, Reg::X4, Reg::SP, off);
            }
            if let Some(g) = v.grid {
                self.asm.ldr(false, Reg::X1, Reg::X0, offsets::VIEW_WIDTH);
                self.asm.ldr(false, Reg::X2, Reg::X0, offsets::VIEW_HEIGHT);
                self.asm.ldr(false, Reg::X3, Reg::X0, offsets::VIEW_DEPTH);
                self.asm.str(false, Reg::X1, Reg::SP, g.width_off);
                self.asm.str(false, Reg::X2, Reg::SP, g.height_off);
                self.asm.sub_imm(false, Reg::X1, Reg::X1, 1);
                self.asm.sub_imm(false, Reg::X2, Reg::X2, 1);
                self.asm.sub_imm(false, Reg::X3, Reg::X3, 1);
                self.asm.str(false, Reg::X1, Reg::SP, g.last_x_off);
                self.asm.str(false, Reg::X2, Reg::SP, g.last_y_off);
                self.asm.str(false, Reg::X3, Reg::SP, g.last_z_off);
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
                    load_fpr(self.asm, VReg::V28, loc, lane);
                    self.asm.str_fp(lane.is_wide(), VReg::V28, out_reg, off);
                } else {
                    load_gpr(self.asm, Reg::X0, loc, lane);
                    self.asm.str(lane.is_wide(), Reg::X0, out_reg, off);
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
        self.asm.str(false, work_reg, Reg::SP, count_off);
        self.asm.str(false, seen_reg, Reg::SP, seen_off);
        // block_end = (seen | (WORK_BLOCK - 1)) + 1
        self.asm.orr_low_bits(
            false,
            Reg::X2,
            seen_reg,
            entelechy_ir::WORK_BLOCK.trailing_zeros(),
        );
        self.asm.add_imm(false, Reg::X2, Reg::X2, 1);
        self.asm.mov_imm32(Reg::X3, budget.wrapping_add(1));
        self.asm.cmp(false, Reg::X2, Reg::X3);
        self.asm.csel(false, Reg::X2, Reg::X2, Reg::X3, Cond::Lo);
        self.asm.str(false, Reg::X2, Reg::SP, next_off);
    }

    pub(crate) fn load_work_from_ctx(&mut self) {
        if self.work_slots.is_none() {
            return;
        }
        self.asm.ldr(false, Reg::X0, Reg::X19, offsets::WORK);
        self.asm.ldr(false, Reg::X1, Reg::X19, offsets::LOOKED);
        self.set_work_count_from(Reg::X0, Reg::X1);
    }

    pub(crate) fn store_work_to_ctx(&mut self) {
        let Some((count_off, _, seen_off)) = self.work_slots else {
            return;
        };
        self.asm.ldr(false, Reg::X0, Reg::SP, count_off);
        self.asm.ldr(false, Reg::X1, Reg::SP, seen_off);
        self.asm.str(false, Reg::X0, Reg::X19, offsets::WORK);
        self.asm.str(false, Reg::X1, Reg::X19, offsets::LOOKED);
    }

    /// Emits a cold failure check: if `cond` holds, branch to a cold stub that
    /// records `code` in `ctx.error` (if currently 0) and jumps back.
    pub(crate) fn emit_fail_if_cond(&mut self, cond: Cond, code: u32) {
        self.may_fail = true;
        let stub = self.asm.label();
        let ret = self.asm.label();
        self.asm.b_cond(cond, stub);
        self.asm.bind(ret);
        self.cold_stubs.push((stub, ret, code));
    }

    /// Records failure `code` directly inline (already inside a cold branch).
    pub(crate) fn emit_record_failure_inline(&mut self, code: u32) {
        self.may_fail = true;
        let already = self.asm.label();
        self.asm.ldr(false, Reg::X16, Reg::X19, offsets::ERROR);
        self.asm.cbnz(false, Reg::X16, already);
        self.asm.mov_imm32(Reg::X16, code);
        self.asm.str(false, Reg::X16, Reg::X19, offsets::ERROR);
        self.asm.bind(already);
    }

    /// Computes linear element index into `dst` (32-bit `W`).
    pub(crate) fn emit_element_index(&mut self, dst: Reg) {
        let c = self.coords.expect("element() requires coordinates");
        self.asm.ldr(false, Reg::X0, Reg::SP, c.z_off);
        self.asm.ldr(false, Reg::X1, Reg::X19, offsets::HEIGHT);
        self.asm.ldr(false, Reg::X2, Reg::SP, c.y_off);
        self.asm.madd(false, Reg::X2, Reg::X0, Reg::X1, Reg::X2); // z * height + y
        self.asm.ldr(false, Reg::X3, Reg::X19, offsets::WIDTH);
        self.asm.ldr(false, Reg::X4, Reg::SP, c.x_off);
        self.asm.madd(false, dst, Reg::X2, Reg::X3, Reg::X4); // (z * h + y) * w + x
    }

    // -------------------------------------------------------------------------
    // Mode::Group Lane Helpers
    // -------------------------------------------------------------------------

    fn emit_open_lanes(&mut self, g: GroupSlots) {
        self.emit_element_index(Reg::X0);
        self.asm.str(false, Reg::X0, Reg::SP, g.first_off);
        // Zero work[0..size], seen[0..size], failed[0..size].
        self.asm.mov_imm32(Reg::X1, 0);
        let init_loop = self.asm.label();
        self.asm.bind(init_loop);
        self.asm.lsl_imm(true, Reg::X2, Reg::X1, 2);
        self.asm
            .add_signed_imm(true, Reg::X3, Reg::SP, i64::from(g.work_off), Reg::X16);
        self.asm.add(true, Reg::X3, Reg::X3, Reg::X2);
        self.asm.str(false, Reg::XZR, Reg::X3, 0);
        self.asm
            .add_signed_imm(true, Reg::X3, Reg::SP, i64::from(g.seen_off), Reg::X16);
        self.asm.add(true, Reg::X3, Reg::X3, Reg::X2);
        self.asm.str(false, Reg::XZR, Reg::X3, 0);
        self.asm
            .add_signed_imm(true, Reg::X3, Reg::SP, i64::from(g.failed_off), Reg::X16);
        self.asm.add(true, Reg::X3, Reg::X3, Reg::X2);
        self.asm.str(false, Reg::XZR, Reg::X3, 0);
        self.asm.add_imm(false, Reg::X1, Reg::X1, 1);
        self.asm.mov_imm32(Reg::X4, g.size);
        self.asm.cmp(false, Reg::X1, Reg::X4);
        self.asm.b_cond(Cond::Lo, init_loop);

        // held.lane = size (meaning no lane failed yet).
        self.asm.mov_imm32(Reg::X0, g.size);
        self.asm.str(false, Reg::X0, Reg::SP, g.held_off);
    }

    fn emit_settle_lanes(&mut self, g: GroupSlots) {
        if self.work_slots.is_none() {
            return;
        }
        self.asm.mov_imm32(Reg::X1, 0);
        let settle_loop = self.asm.label();
        self.asm.bind(settle_loop);
        self.asm
            .add_signed_imm(true, Reg::X2, Reg::SP, i64::from(g.work_off), Reg::X16);
        self.asm.ldr_w_reg_lsl2(Reg::X0, Reg::X2, Reg::X1);
        self.asm.and_low_bits(
            false,
            Reg::X0,
            Reg::X0,
            entelechy_ir::WORK_BLOCK.trailing_zeros(),
        );
        self.asm.uxtw(Reg::X0, Reg::X0);
        self.asm.ldr(true, Reg::X3, Reg::X19, offsets::LEFT);
        self.asm.add(true, Reg::X3, Reg::X3, Reg::X0);
        self.asm.str(true, Reg::X3, Reg::X19, offsets::LEFT);
        self.asm.add_imm(false, Reg::X1, Reg::X1, 1);
        self.asm.mov_imm32(Reg::X4, g.size);
        self.asm.cmp(false, Reg::X1, Reg::X4);
        self.asm.b_cond(Cond::Lo, settle_loop);
    }

    // -------------------------------------------------------------------------
    // Block & Instruction Lowering
    // -------------------------------------------------------------------------

    pub(crate) fn emit_block(&mut self, body: &[Instruction]) {
        let mut i = 0usize;
        while i < body.len() {
            // Pattern A: `ba = x & m; cmp = (ba == 0 | ba != 0); if cmp { ... }`
            // Fuse all three into `TST` + direct branch (or direct `CSEL` when both bodies empty)!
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
                        true,
                    );
                if !is_select || (then.body.is_empty() && otherwise.body.is_empty()) {
                    let prev_ba = Some((body[i].id, bx, bm));
                    if let Op::Binary(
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
                        let cond = ops::emit_compare_flags(self, &body[i + 1], prev_ba);
                        self.emit_if_with_flags(cond, is_select, then, otherwise, &dst_locs);
                        i += 3;
                        continue;
                    }
                }
            }

            // Pattern B: `cmp = (a < b | a == b | !x | ...); if cmp { ... }`
            // Skip `CSET` + `CBZ`/`CMP #0` and branch/select directly on NZCV!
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
                        true,
                    );
                if !is_select || (then.body.is_empty() && otherwise.body.is_empty()) {
                    self.record_constant(if_inst);
                    let cond = ops::emit_compare_flags(self, &body[i], None);
                    self.emit_if_with_flags(cond, is_select, then, otherwise, &dst_locs);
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
        true_cond: Cond,
        is_select: bool,
        then: &entelechy_ir::Block,
        otherwise: &entelechy_ir::Block,
        dst_locs: &[(Loc, Lane)],
    ) {
        if is_select {
            debug_assert!(then.body.is_empty() && otherwise.body.is_empty());
            let tr = self.plan.values[then.result.0 as usize].clone();
            let er = self.plan.values[otherwise.result.0 as usize].clone();
            for (k, &(d, lane)) in dst_locs.iter().enumerate() {
                if lane.is_float() {
                    let vt = regalloc::read_fpr(self.asm, tr[k].0, lane, VReg::V28);
                    let ve = regalloc::read_fpr(self.asm, er[k].0, lane, VReg::V29);
                    let vd = regalloc::dst_fpr(d, VReg::V30);
                    self.asm.fcsel(lane.is_wide(), vd, vt, ve, true_cond);
                    regalloc::commit_fpr(self.asm, d, vd, lane);
                } else {
                    let rd = regalloc::dst_gpr(d, Reg::X2);
                    match (tr[k].0, er[k].0) {
                        (Loc::Const32(1), Loc::Const32(0)) => {
                            self.asm.cset(lane.is_wide(), rd, true_cond);
                        }
                        (Loc::Const32(0), Loc::Const32(1)) => {
                            self.asm.cset(lane.is_wide(), rd, true_cond.invert());
                        }
                        (t_loc, e_loc) => {
                            let rt = if t_loc == Loc::Const32(0) {
                                Reg::XZR
                            } else {
                                regalloc::read_gpr(self.asm, t_loc, lane, Reg::X0)
                            };
                            let re = if e_loc == Loc::Const32(0) {
                                Reg::XZR
                            } else {
                                regalloc::read_gpr(self.asm, e_loc, lane, Reg::X1)
                            };
                            self.asm.csel(lane.is_wide(), rd, rt, re, true_cond);
                        }
                    }
                    regalloc::commit_gpr(self.asm, d, rd, lane);
                }
            }
            return;
        }
        let else_lbl = self.asm.label();
        let join_lbl = self.asm.label();
        self.asm.b_cond(true_cond.invert(), else_lbl);

        self.emit_block(&then.body);
        let then_res = self.plan.values[then.result.0 as usize].clone();
        let moves: Vec<_> = dst_locs
            .iter()
            .zip(&then_res)
            .map(|(&(d, lane), &(s, _))| (d, s, lane))
            .collect();
        emit_parallel_moves(self.asm, &moves);
        self.asm.b(join_lbl);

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
                            self.asm.mov_imm32(Reg::X0, raw[wi]);
                            store_gpr(self.asm, loc, Reg::X0, lane);
                            wi += 1;
                        }
                        Lane::I64 => {
                            let v = u64::from(raw[wi]) | (u64::from(raw[wi + 1]) << 32);
                            self.asm.mov_imm64(Reg::X0, v);
                            store_gpr(self.asm, loc, Reg::X0, lane);
                            wi += 2;
                        }
                        Lane::F32 => {
                            self.asm.fmov_imm32(VReg::V28, raw[wi]);
                            regalloc::store_fpr(self.asm, loc, VReg::V28, lane);
                            wi += 1;
                        }
                        Lane::F64 => {
                            let v = u64::from(raw[wi]) | (u64::from(raw[wi + 1]) << 32);
                            self.asm.fmov_imm64(VReg::V28, v);
                            regalloc::store_fpr(self.asm, loc, VReg::V28, lane);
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
                        self.asm.ldr_fp(lane.is_wide(), VReg::V28, Reg::X21, cur);
                        regalloc::store_fpr(self.asm, loc, VReg::V28, lane);
                    } else {
                        self.asm.ldr(lane.is_wide(), Reg::X0, Reg::X21, cur);
                        store_gpr(self.asm, loc, Reg::X0, lane);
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
                                load_gpr(self.asm, Reg::X0, s, s_lane);
                                self.asm.scvtf(false, false, VReg::V28, Reg::X0);
                                regalloc::store_fpr(self.asm, d, VReg::V28, d_lane);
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
                // Convert tiny pure, fault-free `if`/`else` chains (including nested
                // pure float `if`s such as 3-way voxel DDA) into branchless `CSEL`/`FCSEL`.
                if dst_locs.len() <= 4
                    && scalar_if_is_select_safe(
                        self.module,
                        &then.body,
                        &otherwise.body,
                        &self.types,
                        true,
                    )
                {
                    self.emit_block(&then.body);
                    self.emit_block(&otherwise.body);
                    let tr = self.plan.values[then.result.0 as usize].clone();
                    let er = self.plan.values[otherwise.result.0 as usize].clone();
                    let rc = regalloc::read_gpr(self.asm, c_loc, c_lane, Reg::X3);
                    self.asm.cmp_imm(false, rc, 0);
                    for (k, &(d, lane)) in dst_locs.iter().enumerate() {
                        if lane.is_float() {
                            let vt = regalloc::read_fpr(self.asm, tr[k].0, lane, VReg::V28);
                            let ve = regalloc::read_fpr(self.asm, er[k].0, lane, VReg::V29);
                            let vd = regalloc::dst_fpr(d, VReg::V30);
                            self.asm.fcsel(lane.is_wide(), vd, vt, ve, Cond::Ne);
                            regalloc::commit_fpr(self.asm, d, vd, lane);
                        } else {
                            let rd = regalloc::dst_gpr(d, Reg::X2);
                            match (tr[k].0, er[k].0) {
                                (Loc::Const32(1), Loc::Const32(0)) => {
                                    self.asm.cset(lane.is_wide(), rd, Cond::Ne);
                                }
                                (Loc::Const32(0), Loc::Const32(1)) => {
                                    self.asm.cset(lane.is_wide(), rd, Cond::Eq);
                                }
                                (t_loc, e_loc) => {
                                    let rt = if t_loc == Loc::Const32(0) {
                                        Reg::XZR
                                    } else {
                                        regalloc::read_gpr(self.asm, t_loc, lane, Reg::X0)
                                    };
                                    let re = if e_loc == Loc::Const32(0) {
                                        Reg::XZR
                                    } else {
                                        regalloc::read_gpr(self.asm, e_loc, lane, Reg::X1)
                                    };
                                    self.asm.csel(lane.is_wide(), rd, rt, re, Cond::Ne);
                                }
                            }
                            regalloc::commit_gpr(self.asm, d, rd, lane);
                        }
                    }
                    return;
                }
                let rc = regalloc::read_gpr(self.asm, c_loc, c_lane, Reg::X0);
                let else_lbl = self.asm.label();
                let join_lbl = self.asm.label();
                self.asm.cbz(false, rc, else_lbl);

                self.emit_block(&then.body);
                let then_res = self.plan.values[then.result.0 as usize].clone();
                let moves: Vec<_> = dst_locs
                    .iter()
                    .zip(&then_res)
                    .map(|(&(d, lane), &(s, _))| (d, s, lane))
                    .collect();
                emit_parallel_moves(self.asm, &moves);
                self.asm.b(join_lbl);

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
                self.asm.ldr(false, Reg::X0, Reg::SP, c.x_off);
                self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                regalloc::store_fpr(self.asm, dst_locs[0].0, VReg::V28, Lane::F32);
                self.asm.ldr(false, Reg::X0, Reg::SP, c.y_off);
                self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                regalloc::store_fpr(self.asm, dst_locs[1].0, VReg::V28, Lane::F32);
                if ty == Type::Vec3 {
                    self.asm.ldr(false, Reg::X0, Reg::SP, c.z_off);
                    self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                    regalloc::store_fpr(self.asm, dst_locs[2].0, VReg::V28, Lane::F32);
                }
            }

            Op::Domain => {
                self.asm.ldr(false, Reg::X0, Reg::X19, offsets::WIDTH);
                match ty {
                    Type::Int => store_gpr(self.asm, dst_locs[0].0, Reg::X0, Lane::I32),
                    Type::Vec2 => {
                        self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                        regalloc::store_fpr(self.asm, dst_locs[0].0, VReg::V28, Lane::F32);
                        self.asm.ldr(false, Reg::X0, Reg::X19, offsets::HEIGHT);
                        self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                        regalloc::store_fpr(self.asm, dst_locs[1].0, VReg::V28, Lane::F32);
                    }
                    _ => {
                        self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                        regalloc::store_fpr(self.asm, dst_locs[0].0, VReg::V28, Lane::F32);
                        self.asm.ldr(false, Reg::X0, Reg::X19, offsets::HEIGHT);
                        self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                        regalloc::store_fpr(self.asm, dst_locs[1].0, VReg::V28, Lane::F32);
                        self.asm.ldr(false, Reg::X0, Reg::X19, offsets::DEPTH);
                        self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                        regalloc::store_fpr(self.asm, dst_locs[2].0, VReg::V28, Lane::F32);
                    }
                }
            }

            Op::Element => {
                self.emit_element_index(Reg::X0);
                store_gpr(self.asm, dst_locs[0].0, Reg::X0, Lane::I32);
            }

            Op::Time => {
                self.asm.ldr_fp(false, VReg::V28, Reg::X19, offsets::TIME);
                regalloc::store_fpr(self.asm, dst_locs[0].0, VReg::V28, Lane::F32);
            }
            Op::Clock => {
                self.asm.ldr_fp(true, VReg::V28, Reg::X19, offsets::CLOCK);
                regalloc::store_fpr(self.asm, dst_locs[0].0, VReg::V28, Lane::F64);
            }
            Op::Rate => {
                self.asm.ldr_fp(false, VReg::V28, Reg::X19, offsets::RATE);
                regalloc::store_fpr(self.asm, dst_locs[0].0, VReg::V28, Lane::F32);
            }
            Op::Queued => {
                self.asm.ldr(false, Reg::X0, Reg::X19, offsets::QUEUED);
                store_gpr(self.asm, dst_locs[0].0, Reg::X0, Lane::I32);
            }
            Op::Pointer => {
                self.asm
                    .ldr_fp(false, VReg::V28, Reg::X19, offsets::POINTER);
                regalloc::store_fpr(self.asm, dst_locs[0].0, VReg::V28, Lane::F32);
                self.asm
                    .ldr_fp(false, VReg::V28, Reg::X19, offsets::POINTER + 4);
                regalloc::store_fpr(self.asm, dst_locs[1].0, VReg::V28, Lane::F32);
            }
            Op::Wheel => {
                self.asm.ldr_fp(false, VReg::V28, Reg::X19, offsets::WHEEL);
                regalloc::store_fpr(self.asm, dst_locs[0].0, VReg::V28, Lane::F32);
                self.asm
                    .ldr_fp(false, VReg::V28, Reg::X19, offsets::WHEEL + 4);
                regalloc::store_fpr(self.asm, dst_locs[1].0, VReg::V28, Lane::F32);
            }
            Op::Pads => {
                self.asm.ldr(false, Reg::X0, Reg::X19, offsets::PADS);
                store_gpr(self.asm, dst_locs[0].0, Reg::X0, Lane::I32);
            }
            Op::Window => {
                self.asm.ldr_fp(false, VReg::V28, Reg::X19, offsets::WINDOW);
                regalloc::store_fpr(self.asm, dst_locs[0].0, VReg::V28, Lane::F32);
                self.asm
                    .ldr_fp(false, VReg::V28, Reg::X19, offsets::WINDOW + 4);
                regalloc::store_fpr(self.asm, dst_locs[1].0, VReg::V28, Lane::F32);
            }
            Op::Scale => {
                self.asm.ldr_fp(false, VReg::V28, Reg::X19, offsets::SCALE);
                regalloc::store_fpr(self.asm, dst_locs[0].0, VReg::V28, Lane::F32);
            }
            Op::Stick(which) => {
                let (w_loc, w_lane) = self.plan.values[which.0 as usize][0];
                load_gpr(self.asm, Reg::X0, w_loc, w_lane);
                // Check unsigned `which < 3` -> load sticks[which], else (0.0, 0.0).
                self.asm.cmp_imm(false, Reg::X0, 3);
                let in_range = self.asm.label();
                let done = self.asm.label();
                self.asm.b_cond(Cond::Lo, in_range);
                self.asm.fmov_imm32(VReg::V28, 0);
                self.asm.fmov_imm32(VReg::V29, 0);
                self.asm.b(done);
                self.asm.bind(in_range);
                self.asm.uxtw(Reg::X1, Reg::X0);
                self.asm.add_signed_imm(
                    true,
                    Reg::X2,
                    Reg::X19,
                    i64::from(offsets::STICKS),
                    Reg::X16,
                );
                self.asm.add_lsl(true, Reg::X2, Reg::X2, Reg::X1, 3);
                self.asm.ldr_fp(false, VReg::V28, Reg::X2, 0);
                self.asm.ldr_fp(false, VReg::V29, Reg::X2, 4);
                self.asm.bind(done);
                regalloc::store_fpr(self.asm, dst_locs[0].0, VReg::V28, Lane::F32);
                regalloc::store_fpr(self.asm, dst_locs[1].0, VReg::V29, Lane::F32);
            }
            Op::PointerDown => {
                self.asm.mov(true, Reg::X0, Reg::X19);
                self.asm.mov_imm32(Reg::X1, 0);
                self.asm
                    .call_abs(crate::entelechy_jit_button as *const () as usize);
                store_gpr(self.asm, dst_locs[0].0, Reg::X0, Lane::I32);
            }
            Op::Button(code) => {
                let (c_loc, c_lane) = self.plan.values[code.0 as usize][0];
                load_gpr(self.asm, Reg::X1, c_loc, c_lane);
                self.asm.mov(true, Reg::X0, Reg::X19);
                self.asm
                    .call_abs(crate::entelechy_jit_button as *const () as usize);
                store_gpr(self.asm, dst_locs[0].0, Reg::X0, Lane::I32);
            }
            Op::Key(code) => {
                let (c_loc, c_lane) = self.plan.values[code.0 as usize][0];
                load_gpr(self.asm, Reg::X1, c_loc, c_lane);
                self.asm.mov(true, Reg::X0, Reg::X19);
                self.asm
                    .call_abs(crate::entelechy_jit_key as *const () as usize);
                store_gpr(self.asm, dst_locs[0].0, Reg::X0, Lane::I32);
            }
            Op::Typed(k) => {
                let (k_loc, k_lane) = self.plan.values[k.0 as usize][0];
                load_gpr(self.asm, Reg::X1, k_loc, k_lane);
                self.asm.mov(true, Reg::X0, Reg::X19);
                self.asm
                    .call_abs(crate::entelechy_jit_typed as *const () as usize);
                store_gpr(self.asm, dst_locs[0].0, Reg::X0, Lane::I32);
            }

            Op::Count(input) => {
                if let Some(sv) = self.settled_views[*input as usize] {
                    self.asm.ldr(false, Reg::X0, Reg::SP, sv.count_off);
                } else if let Some(off) =
                    self.light_views[*input as usize].and_then(|lv| lv.count_off)
                {
                    self.asm.ldr(false, Reg::X0, Reg::SP, off);
                } else {
                    self.load_view_ptr(Reg::X1, *input);
                    self.asm.ldr(false, Reg::X0, Reg::X1, offsets::VIEW_COUNT);
                }
                store_gpr(self.asm, dst_locs[0].0, Reg::X0, Lane::I32);
            }

            Op::Size(input) => {
                self.load_view_ptr(Reg::X1, *input);
                self.asm.ldr(false, Reg::X0, Reg::X1, offsets::VIEW_WIDTH);
                match ty {
                    Type::Int => store_gpr(self.asm, dst_locs[0].0, Reg::X0, Lane::I32),
                    Type::Vec2 => {
                        self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                        regalloc::store_fpr(self.asm, dst_locs[0].0, VReg::V28, Lane::F32);
                        self.asm.ldr(false, Reg::X0, Reg::X1, offsets::VIEW_HEIGHT);
                        self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                        regalloc::store_fpr(self.asm, dst_locs[1].0, VReg::V28, Lane::F32);
                    }
                    _ => {
                        self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                        regalloc::store_fpr(self.asm, dst_locs[0].0, VReg::V28, Lane::F32);
                        self.asm.ldr(false, Reg::X0, Reg::X1, offsets::VIEW_HEIGHT);
                        self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                        regalloc::store_fpr(self.asm, dst_locs[1].0, VReg::V28, Lane::F32);
                        self.asm.ldr(false, Reg::X0, Reg::X1, offsets::VIEW_DEPTH);
                        self.asm.ucvtf(false, false, VReg::V28, Reg::X0);
                        regalloc::store_fpr(self.asm, dst_locs[2].0, VReg::V28, Lane::F32);
                    }
                }
            }

            Op::Sample(input) => {
                ops::emit_sample(self, *input, &dst_locs);
            }
            Op::At(input, address) => {
                ops::emit_at(self, id, *input, *address, &dst_locs);
            }
            Op::Part { input, at, path } => {
                ops::emit_part(self, id, *input, *at, path, &dst_locs);
            }
            Op::AtLinear(input, position) => {
                ops::emit_at_linear(self, *input, *position, &dst_locs);
            }
            Op::AtFiltered {
                input,
                at,
                repeat,
                lod,
                grad,
            } => {
                ops::emit_at_filtered(self, *input, *at, *repeat, *lod, *grad, &dst_locs);
            }
            Op::Put(input, address, value) => {
                ops::emit_put(self, *input, *address, *value, ty, &dst_locs);
            }
            Op::Emit(pair) => {
                self.may_fail = true;
                let src = self.plan.values[pair.0 as usize].clone();
                let mut off = 0i32;
                let mut word_count = 0u32;
                for &(loc, lane) in &src {
                    if lane.is_float() {
                        load_fpr(self.asm, VReg::V28, loc, lane);
                        self.asm
                            .str_fp(lane.is_wide(), VReg::V28, Reg::SP, self.scratch_off + off);
                    } else {
                        load_gpr(self.asm, Reg::X0, loc, lane);
                        self.asm
                            .str(lane.is_wide(), Reg::X0, Reg::SP, self.scratch_off + off);
                    }
                    off += lane.bytes() as i32;
                    word_count += lane.bytes() / 4;
                }
                self.emit_element_index(Reg::X1);
                self.asm.mov(true, Reg::X0, Reg::X19);
                self.asm.add_signed_imm(
                    true,
                    Reg::X2,
                    Reg::SP,
                    i64::from(self.scratch_off),
                    Reg::X16,
                );
                self.asm.mov_imm32(Reg::X3, word_count);
                self.asm
                    .call_abs(crate::entelechy_jit_emit as *const () as usize);
                // Yields the pair.
                let moves: Vec<_> = dst_locs
                    .iter()
                    .zip(&src)
                    .map(|(&(d, lane), &(s, _))| (d, s, lane))
                    .collect();
                emit_parallel_moves(self.asm, &moves);
            }

            Op::Spend(loop_val) => {
                let ran_loc = self.plan.loop_idx[&loop_val.0];
                load_gpr(self.asm, Reg::X0, ran_loc, Lane::I32);
                if let Some((count_off, _, _)) = self.work_slots {
                    self.asm.ldr(false, Reg::X1, Reg::SP, count_off);
                    self.asm.add(false, Reg::X1, Reg::X1, Reg::X0);
                    self.asm.str(false, Reg::X1, Reg::SP, count_off);
                }
                store_gpr(self.asm, dst_locs[0].0, Reg::X0, Lane::I32);
            }

            Op::Look => {
                self.emit_look(dst_locs[0].0);
            }

            Op::Lane => {
                let off = self.running_lane_off.expect("lane() inside Op::Lanes");
                self.asm.ldr(false, Reg::X0, Reg::SP, off);
                store_gpr(self.asm, dst_locs[0].0, Reg::X0, Lane::I32);
            }
            Op::Exchange(..) => unreachable!("Mode::Group lowered by entelechy_ir::lanes"),
            Op::Lanes { body } => {
                self.emit_lanes(id, ty, body, &dst_locs);
            }
            Op::Meet(_) => {
                self.emit_meet(dst_locs[0].0);
            }
        }
    }

    pub(crate) fn load_view_ptr(&mut self, dst: Reg, input: u32) {
        let off = (input as i64) * offsets::VIEW_SIZE;
        self.asm.add_signed_imm(true, dst, Reg::X20, off, Reg::X16);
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

        // Determine base pointer into `X1`.
        let arr_locs = self.plan.values[array.0 as usize].clone();
        if let Some(const_words) = self.constants.get(&array.0).cloned()
            && matches!(self.types[array.0 as usize], Type::Struct(_))
        {
            let lbl = *self.const_array_labels.entry(array.0).or_insert_with(|| {
                let l = self.asm.label();
                self.rodata_tables.push((l, const_words));
                l
            });
            self.asm.adr(Reg::X1, lbl);
        } else if let Some(base_off) = is_contiguous_stack(&arr_locs) {
            self.asm
                .add_signed_imm(true, Reg::X1, Reg::SP, i64::from(base_off), Reg::X16);
        } else {
            // Materialize array into `subscript_tmp_off`.
            let mut off = 0i32;
            for &(loc, lane) in &arr_locs {
                if lane.is_float() {
                    load_fpr(self.asm, VReg::V28, loc, lane);
                    self.asm.str_fp(
                        lane.is_wide(),
                        VReg::V28,
                        Reg::SP,
                        self.subscript_tmp_off + off,
                    );
                } else {
                    load_gpr(self.asm, Reg::X0, loc, lane);
                    self.asm.str(
                        lane.is_wide(),
                        Reg::X0,
                        Reg::SP,
                        self.subscript_tmp_off + off,
                    );
                }
                off += lane.bytes() as i32;
            }
            self.asm.add_signed_imm(
                true,
                Reg::X1,
                Reg::SP,
                i64::from(self.subscript_tmp_off),
                Reg::X16,
            );
        }

        // Load & clamp index into `W0`.
        let (i_loc, i_lane) = self.plan.values[index.0 as usize][0];
        load_gpr(self.asm, Reg::X0, i_loc, i_lane);
        if self.safety.in_bounds_subscript.contains(&id) {
            self.elided_checks += 1;
        } else {
            // clamp(0, count - 1)
            self.asm.cmp_imm(false, Reg::X0, 0);
            self.asm.csel(false, Reg::X0, Reg::X0, Reg::XZR, Cond::Gt);
            self.asm
                .mov_imm32(Reg::X2, (count as u32).saturating_sub(1));
            self.asm.cmp(false, Reg::X0, Reg::X2);
            self.asm.csel(false, Reg::X0, Reg::X0, Reg::X2, Cond::Lt);
        }

        // X1 += u64(W0) * elem_bytes
        if elem_bytes.is_power_of_two() && elem_bytes <= 8 {
            let shift = elem_bytes.trailing_zeros();
            self.asm.uxtw(Reg::X0, Reg::X0);
            self.asm.add_lsl(true, Reg::X1, Reg::X1, Reg::X0, shift);
        } else {
            self.asm.mov_imm32(Reg::X2, elem_bytes);
            self.asm.umull(Reg::X0, Reg::X0, Reg::X2);
            self.asm.add(true, Reg::X1, Reg::X1, Reg::X0);
        }

        let mut off = 0i32;
        for &(d, lane) in dst_locs {
            if lane.is_float() {
                self.asm.ldr_fp(lane.is_wide(), VReg::V28, Reg::X1, off);
                regalloc::store_fpr(self.asm, d, VReg::V28, lane);
            } else {
                self.asm.ldr(lane.is_wide(), Reg::X0, Reg::X1, off);
                store_gpr(self.asm, d, Reg::X0, lane);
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

        // Pack argument lanes into X2..X7, V0..V7, and overflow buffer at `call_arg_off`.
        let mut next_gpr = 2u8;
        let mut next_fpr = 0u8;
        let mut ovf_off = 0i32;
        let mut gpr_moves: Vec<(Loc, Loc, Lane)> = Vec::new();
        let mut fpr_moves: Vec<(Loc, Loc, Lane)> = Vec::new();

        for arg in args {
            let locs = self.plan.values[arg.0 as usize].clone();
            for (loc, lane) in locs {
                if lane.is_float() {
                    if next_fpr < 8 {
                        fpr_moves.push((Loc::Fpr(VReg(next_fpr)), loc, lane));
                        next_fpr += 1;
                    } else {
                        if lane.is_wide() {
                            ovf_off = (ovf_off + 7) & !7;
                        }
                        load_fpr(self.asm, VReg::V28, loc, lane);
                        self.asm.str_fp(
                            lane.is_wide(),
                            VReg::V28,
                            Reg::SP,
                            self.call_arg_off + ovf_off,
                        );
                        ovf_off += lane.bytes() as i32;
                    }
                } else if next_gpr < 8 {
                    gpr_moves.push((Loc::Gpr(Reg(next_gpr)), loc, lane));
                    next_gpr += 1;
                } else {
                    if lane.is_wide() {
                        ovf_off = (ovf_off + 7) & !7;
                    }
                    load_gpr(self.asm, Reg::X0, loc, lane);
                    self.asm.str(
                        lane.is_wide(),
                        Reg::X0,
                        Reg::SP,
                        self.call_arg_off + ovf_off,
                    );
                    ovf_off += lane.bytes() as i32;
                }
            }
        }
        emit_parallel_moves(self.asm, &gpr_moves);
        emit_parallel_moves(self.asm, &fpr_moves);

        if !self.fn_reg_return[callee_idx] {
            self.asm.add_signed_imm(
                true,
                Reg::X1,
                Reg::SP,
                i64::from(self.call_out_off),
                Reg::X16,
            );
        }
        if ovf_off > 0 {
            self.asm.add_signed_imm(
                true,
                Reg::X8,
                Reg::SP,
                i64::from(self.call_arg_off),
                Reg::X16,
            );
        }
        self.asm.bl(self.fn_labels[callee_idx]);

        // Store the return value BEFORE `load_work_from_ctx()`, which clobbers X0..X3!
        if self.fn_reg_return[callee_idx] {
            let (d, lane) = dst_locs[0];
            if lane.is_float() {
                regalloc::store_fpr(self.asm, d, VReg::V0, lane);
            } else {
                store_gpr(self.asm, d, Reg::X0, lane);
            }
        } else {
            let mut off = 0i32;
            for &(d, lane) in dst_locs {
                if lane.is_float() {
                    self.asm
                        .ldr_fp(lane.is_wide(), VReg::V28, Reg::SP, self.call_out_off + off);
                    regalloc::store_fpr(self.asm, d, VReg::V28, lane);
                } else {
                    self.asm
                        .ldr(lane.is_wide(), Reg::X0, Reg::SP, self.call_out_off + off);
                    store_gpr(self.asm, d, Reg::X0, lane);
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

        // Fast path 1: pure-constant dense `match` -> branchless rodata LUT!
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
            load_gpr(self.asm, Reg::X0, s_loc, s_lane);
            // slot = umin(u32(val.wrapping_sub(lo)), span)
            self.asm.mov_imm32(Reg::X1, tbl.lo as u32);
            self.asm.sub(false, Reg::X0, Reg::X0, Reg::X1);
            self.asm.mov_imm32(Reg::X2, tbl.span as u32);
            self.asm.cmp(false, Reg::X0, Reg::X2);
            self.asm.csel(false, Reg::X0, Reg::X0, Reg::X2, Cond::Lo);
            self.asm.uxtw(Reg::X0, Reg::X0);
            self.asm.adr(Reg::X3, lut_lbl);
            let stride = (tbl.nwords * 4) as u32;
            if stride.is_power_of_two() && stride <= 16 {
                self.asm
                    .add_lsl(true, Reg::X3, Reg::X3, Reg::X0, stride.trailing_zeros());
            } else {
                self.asm.mov_imm32(Reg::X1, stride);
                self.asm.umull(Reg::X0, Reg::X0, Reg::X1);
                self.asm.add(true, Reg::X3, Reg::X3, Reg::X0);
            }
            for (k, &(d, lane)) in dst_locs.iter().enumerate() {
                let off = (k * 4) as i32;
                if lane.is_float() {
                    self.asm.ldr_fp(false, VReg::V28, Reg::X3, off);
                    regalloc::store_fpr(self.asm, d, VReg::V28, lane);
                } else {
                    self.asm.ldr(false, Reg::X0, Reg::X3, off);
                    store_gpr(self.asm, d, Reg::X0, lane);
                }
            }
            return;
        }

        // General `Op::Match`: PC-relative jump table when dense, else compare chain.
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

        if let Some((lo, span)) = dense_bounds {
            let jt_lbl = self.asm.label();
            let mut entries = vec![default_lbl; span];
            for &(v, idx) in &all {
                entries[(v as i64 - lo as i64) as usize] = arm_lbls[idx];
            }
            self.jump_tables.push((jt_lbl, entries));

            let r_idx = if lo == 0 {
                regalloc::read_gpr(self.asm, s_loc, s_lane, Reg::X0)
            } else {
                load_gpr(self.asm, Reg::X0, s_loc, s_lane);
                if (0..4096).contains(&lo) {
                    self.asm.sub_imm(false, Reg::X0, Reg::X0, lo as u32);
                } else {
                    self.asm.mov_imm32(Reg::X1, lo as u32);
                    self.asm.sub(false, Reg::X0, Reg::X0, Reg::X1);
                }
                Reg::X0
            };
            if span < 4096 {
                self.asm.cmp_imm(false, r_idx, span as u32);
            } else {
                self.asm.mov_imm32(Reg::X2, span as u32);
                self.asm.cmp(false, r_idx, Reg::X2);
            }
            self.asm.b_cond(Cond::Hs, default_lbl);
            self.asm.adr(Reg::X17, jt_lbl);
            self.asm.ldrsw_reg_uxtw2(Reg::X16, Reg::X17, r_idx);
            self.asm.add(true, Reg::X17, Reg::X17, Reg::X16);
            self.asm.br(Reg::X17);
        } else {
            let r_scr = regalloc::read_gpr(self.asm, s_loc, s_lane, Reg::X0);
            for &(v, idx) in &all {
                if (0..4096).contains(&v) {
                    self.asm.cmp_imm(false, r_scr, v as u32);
                } else if (-4095..0).contains(&v) {
                    self.asm.cmn_imm(false, r_scr, (-v) as u32);
                } else {
                    self.asm.mov_imm32(Reg::X1, v as u32);
                    self.asm.cmp(false, r_scr, Reg::X1);
                }
                self.asm.b_cond(Cond::Eq, arm_lbls[idx]);
            }
            self.asm.b(default_lbl);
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
            self.asm.b(join_lbl);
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
        // Initialize carried state (= `dst_locs`) from `init`.
        let init_locs = self.plan.values[init.0 as usize].clone();
        let init_moves: Vec<_> = dst_locs
            .iter()
            .zip(&init_locs)
            .map(|(&(d, lane), &(s, _))| (d, s, lane))
            .collect();
        emit_parallel_moves(self.asm, &init_moves);

        // Initialize loop counter `idx = 0`.
        let idx_loc = self.plan.loop_idx[&id.0];
        self.asm.mov_imm32(Reg::X0, 0);
        store_gpr(self.asm, idx_loc, Reg::X0, Lane::I32);

        let exit_lbl = self.asm.label();
        let limit_loc = if let Some(b_id) = bound {
            let lim_loc = self.plan.loop_limit[&id.0];
            let (b_loc, b_lane) = self.plan.values[b_id.0 as usize][0];
            load_gpr(self.asm, Reg::X0, b_loc, b_lane);
            // Clamp to `0..=count`.
            self.asm.cmp_imm(false, Reg::X0, 0);
            self.asm.b_cond(Cond::Le, exit_lbl);
            self.asm.mov_imm32(Reg::X1, count);
            self.asm.cmp(false, Reg::X0, Reg::X1);
            self.asm.csel(false, Reg::X0, Reg::X0, Reg::X1, Cond::Lt);
            store_gpr(self.asm, lim_loc, Reg::X0, Lane::I32);
            Some(lim_loc)
        } else {
            if count == 0 {
                self.asm.b(exit_lbl);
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
                let cond = ops::emit_compare_flags(
                    self,
                    &u_block.body[ulen - 1],
                    Some((u_block.body[ulen - 2].id, bx, bm)),
                );
                self.asm.b_cond(cond, exit_lbl);
            } else if ulen >= 1
                && u_block.body[ulen - 1].id == u_block.result
                && self.use_counts[u_block.body[ulen - 1].id.0 as usize] == 1
                && ops::is_fusable_cond(self, &u_block.body[ulen - 1])
            {
                self.emit_block(&u_block.body[..ulen - 1]);
                let cond = ops::emit_compare_flags(self, &u_block.body[ulen - 1], None);
                self.asm.b_cond(cond, exit_lbl);
            } else {
                self.emit_block(&u_block.body);
                let (u_loc, u_lane) = self.plan.values[u_block.result.0 as usize][0];
                let ru = regalloc::read_gpr(self.asm, u_loc, u_lane, Reg::X0);
                self.asm.cbnz(false, ru, exit_lbl);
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

        // idx += 1; branch back if idx < limit (unsigned) — direct-register when in GPR!
        let r_idx = match idx_loc {
            Loc::Gpr(r) => {
                self.asm.add_imm(false, r, r, 1);
                r
            }
            _ => {
                load_gpr(self.asm, Reg::X0, idx_loc, Lane::I32);
                self.asm.add_imm(false, Reg::X0, Reg::X0, 1);
                store_gpr(self.asm, idx_loc, Reg::X0, Lane::I32);
                Reg::X0
            }
        };
        if let Some(lim_loc) = limit_loc {
            let r_lim = regalloc::read_gpr(self.asm, lim_loc, Lane::I32, Reg::X1);
            self.asm.cmp(false, r_idx, r_lim);
        } else if count < 4096 {
            self.asm.cmp_imm(false, r_idx, count);
        } else {
            self.asm.mov_imm32(Reg::X1, count);
            self.asm.cmp(false, r_idx, Reg::X1);
        }
        self.asm.b_cond(Cond::Lo, hdr_lbl);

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

        self.asm.mov_imm32(Reg::X0, 0);
        store_gpr(self.asm, idx_loc, Reg::X0, Lane::I32);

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

        // ptr = SP + base_off + idx * stride
        load_gpr(self.asm, Reg::X0, idx_loc, Lane::I32);
        self.asm.mov_imm32(Reg::X1, stride);
        self.asm.umull(Reg::X0, Reg::X0, Reg::X1);
        self.asm
            .add_signed_imm(true, Reg::X2, Reg::SP, i64::from(base_off), Reg::X16);
        self.asm.add(true, Reg::X2, Reg::X2, Reg::X0);

        for (&(loc, lane), off) in elem_locs.iter().zip(byte_offsets(elem_lanes)) {
            if lane.is_float() {
                load_fpr(self.asm, VReg::V28, loc, lane);
                self.asm
                    .str_fp(lane.is_wide(), VReg::V28, Reg::X2, off as i32);
            } else {
                load_gpr(self.asm, Reg::X0, loc, lane);
                self.asm.str(lane.is_wide(), Reg::X0, Reg::X2, off as i32);
            }
        }

        load_gpr(self.asm, Reg::X0, idx_loc, Lane::I32);
        self.asm.add_imm(false, Reg::X0, Reg::X0, 1);
        store_gpr(self.asm, idx_loc, Reg::X0, Lane::I32);
        self.asm.mov_imm32(Reg::X1, count);
        self.asm.cmp(false, Reg::X0, Reg::X1);
        self.asm.b_cond(Cond::Lo, hdr_lbl);

        self.loops.pop();
        // `dst_locs` ALREADY point to `base_off + off` (allocated from `array_slots`)!
        debug_assert!(dst_locs.iter().all(|(l, _)| matches!(l, Loc::Stack(_))));
    }

    fn emit_look(&mut self, dst: Loc) {
        let (Some(budget), Some((count_off, next_off, seen_off))) = (self.budget, self.work_slots)
        else {
            self.asm.mov_imm32(Reg::X0, 0);
            store_gpr(self.asm, dst, Reg::X0, Lane::I32);
            return;
        };
        let done_lbl = self.asm.label();
        let exhausted_lbl = self.asm.label();
        let overrun_lbl = self.asm.label();

        self.asm.mov_imm32(Reg::X0, 0); // stop = 0
        self.asm.ldr(false, Reg::X1, Reg::SP, count_off);
        self.asm.ldr(false, Reg::X2, Reg::SP, next_off);
        self.asm.cmp(false, Reg::X1, Reg::X2);
        self.asm.b_cond(Cond::Lo, done_lbl);

        // Check `work > budget`.
        self.asm.mov_imm32(Reg::X3, budget);
        self.asm.cmp(false, Reg::X1, Reg::X3);
        self.asm.b_cond(Cond::Hi, exhausted_lbl);

        // filled = (work >> shift) - (seen >> shift)
        let shift = entelechy_ir::WORK_BLOCK.trailing_zeros();
        self.asm.lsr_imm(false, Reg::X4, Reg::X1, shift);
        self.asm.ldr(false, Reg::X5, Reg::SP, seen_off);
        self.asm.lsr_imm(false, Reg::X5, Reg::X5, shift);
        self.asm.sub(false, Reg::X4, Reg::X4, Reg::X5); // filled

        // Atomic fetch-add on `*ctx.run_blocks` (uses only non-allocatable `X0..X5`).
        self.asm.ldr(true, Reg::X2, Reg::X19, offsets::RUN_BLOCKS);
        let atomic_retry = self.asm.label();
        self.asm.bind(atomic_retry);
        self.asm.ldaxr_w(Reg::X3, Reg::X2);
        self.asm.add(false, Reg::X5, Reg::X3, Reg::X4); // total
        self.asm.stlxr_w(Reg::X3, Reg::X5, Reg::X2);
        self.asm.cbnz(false, Reg::X3, atomic_retry);

        self.asm.ldr(false, Reg::X3, Reg::X19, offsets::RUN_LIMIT);
        self.asm.cmp(false, Reg::X5, Reg::X3);
        self.asm.b_cond(Cond::Hi, overrun_lbl);

        // Still under run limit: advance `seen` & `next`.
        self.set_work_count_from(Reg::X1, Reg::X1);
        self.asm.mov_imm32(Reg::X0, 0);
        self.asm.b(done_lbl);

        self.asm.bind(overrun_lbl);
        self.emit_record_failure_inline(failure::OVERRUN);
        self.asm.mov_imm32(Reg::X1, budget.wrapping_add(1));
        self.asm.str(false, Reg::X1, Reg::SP, count_off);
        self.asm.mov_imm32(Reg::X0, 1);
        self.asm.b(done_lbl);

        self.asm.bind(exhausted_lbl);
        self.emit_record_failure_inline(failure::EXHAUSTED);
        self.asm.mov_imm32(Reg::X0, 1);

        self.asm.bind(done_lbl);
        store_gpr(self.asm, dst, Reg::X0, Lane::I32);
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

        self.asm.mov_imm32(Reg::X0, 0);
        store_gpr(self.asm, idx_loc, Reg::X0, Lane::I32);

        let hdr_lbl = self.asm.label();
        let latch_lbl = self.asm.label();
        let ok_err_lbl = self.asm.label();

        self.asm.bind(hdr_lbl);
        // Save lane index into `g.lane_off` so `Op::Lane` can read it.
        load_gpr(self.asm, Reg::X0, idx_loc, Lane::I32);
        self.asm.str(false, Reg::X0, Reg::SP, g.lane_off);

        // Skip lane if `failed[lane] != 0`.
        self.asm
            .add_signed_imm(true, Reg::X1, Reg::SP, i64::from(g.failed_off), Reg::X16);
        self.asm.uxtw(Reg::X0, Reg::X0);
        self.asm.ldr_w_reg_lsl2(Reg::X2, Reg::X1, Reg::X0);
        self.asm.cbnz(false, Reg::X2, latch_lbl);

        // Compute lane's `(x, y, z)` from `element = g.first + lane` into dedicated lane slots.
        let around_coords = self.coords;
        self.asm.ldr(false, Reg::X1, Reg::SP, g.first_off);
        self.asm.add(false, Reg::X1, Reg::X1, Reg::X0); // element
        self.asm.ldr(false, Reg::X2, Reg::X19, offsets::WIDTH);
        self.asm.ldr(false, Reg::X3, Reg::X19, offsets::HEIGHT);
        self.asm.udiv(false, Reg::X4, Reg::X1, Reg::X2); // row = element / width
        self.asm.msub(false, Reg::X5, Reg::X4, Reg::X2, Reg::X1); // x = element % width
        self.asm.str(false, Reg::X5, Reg::SP, g.lane_x_off);
        self.asm.udiv(false, Reg::X2, Reg::X4, Reg::X3); // z = row / height
        self.asm.msub(false, Reg::X5, Reg::X2, Reg::X3, Reg::X4); // y = row % height
        self.asm.str(false, Reg::X5, Reg::SP, g.lane_y_off);
        self.asm.str(false, Reg::X2, Reg::SP, g.lane_z_off);
        self.coords = Some(CoordSlots {
            x_off: g.lane_x_off,
            y_off: g.lane_y_off,
            z_off: g.lane_z_off,
        });

        // Restore lane's work/seen if counting.
        if self.work_slots.is_some() {
            self.asm.ldr(false, Reg::X0, Reg::SP, g.lane_off);
            self.asm.uxtw(Reg::X0, Reg::X0);
            self.asm
                .add_signed_imm(true, Reg::X2, Reg::SP, i64::from(g.work_off), Reg::X16);
            self.asm.ldr_w_reg_lsl2(Reg::X3, Reg::X2, Reg::X0);
            self.asm
                .add_signed_imm(true, Reg::X2, Reg::SP, i64::from(g.seen_off), Reg::X16);
            self.asm.ldr_w_reg_lsl2(Reg::X4, Reg::X2, Reg::X0);
            self.set_work_count_from(Reg::X3, Reg::X4);
        }

        let prev_lane = self.running_lane_off.replace(g.lane_off);
        self.emit_block(&body.body);
        self.running_lane_off = prev_lane;
        self.coords = around_coords;

        // Store lane's result into `base_off + lane * stride`.
        let elem_locs = self.plan.values[body.result.0 as usize].clone();
        self.asm.ldr(false, Reg::X0, Reg::SP, g.lane_off);
        self.asm.mov_imm32(Reg::X1, stride);
        self.asm.umull(Reg::X0, Reg::X0, Reg::X1);
        self.asm
            .add_signed_imm(true, Reg::X2, Reg::SP, i64::from(base_off), Reg::X16);
        self.asm.add(true, Reg::X2, Reg::X2, Reg::X0);
        for (&(loc, lane), off) in elem_locs.iter().zip(byte_offsets(elem_lanes)) {
            if lane.is_float() {
                load_fpr(self.asm, VReg::V28, loc, lane);
                self.asm
                    .str_fp(lane.is_wide(), VReg::V28, Reg::X2, off as i32);
            } else {
                load_gpr(self.asm, Reg::X0, loc, lane);
                self.asm.str(lane.is_wide(), Reg::X0, Reg::X2, off as i32);
            }
        }

        // Save lane's updated work/seen.
        if let Some((count_off, _, seen_off)) = self.work_slots {
            self.asm.ldr(false, Reg::X0, Reg::SP, g.lane_off);
            self.asm.uxtw(Reg::X0, Reg::X0);
            self.asm.ldr(false, Reg::X3, Reg::SP, count_off);
            self.asm.ldr(false, Reg::X4, Reg::SP, seen_off);
            self.asm
                .add_signed_imm(true, Reg::X2, Reg::SP, i64::from(g.work_off), Reg::X16);
            self.asm.add_lsl(true, Reg::X2, Reg::X2, Reg::X0, 2);
            self.asm.str(false, Reg::X3, Reg::X2, 0);
            self.asm
                .add_signed_imm(true, Reg::X2, Reg::SP, i64::from(g.seen_off), Reg::X16);
            self.asm.add_lsl(true, Reg::X2, Reg::X2, Reg::X0, 2);
            self.asm.str(false, Reg::X4, Reg::X2, 0);
        }

        // If `ctx.error != 0`, mark lane failed, keep lowest failing lane in `held`, clear `ctx.error`.
        self.asm.ldr(false, Reg::X1, Reg::X19, offsets::ERROR);
        self.asm.cbz(false, Reg::X1, ok_err_lbl);
        self.asm.ldr(false, Reg::X0, Reg::SP, g.lane_off);
        self.asm.uxtw(Reg::X0, Reg::X0);
        self.asm
            .add_signed_imm(true, Reg::X2, Reg::SP, i64::from(g.failed_off), Reg::X16);
        self.asm.add_lsl(true, Reg::X2, Reg::X2, Reg::X0, 2);
        self.asm.mov_imm32(Reg::X3, 1);
        self.asm.str(false, Reg::X3, Reg::X2, 0);

        self.asm.ldr(false, Reg::X4, Reg::SP, g.held_off);
        self.asm.cmp(false, Reg::X0, Reg::X4);
        let not_lower = self.asm.label();
        self.asm.b_cond(Cond::Hs, not_lower);
        self.asm.ldr(false, Reg::X5, Reg::SP, g.first_off);
        self.asm.add(false, Reg::X5, Reg::X5, Reg::X0);
        self.asm.str(false, Reg::X0, Reg::SP, g.held_off);
        self.asm.str(false, Reg::X1, Reg::SP, g.held_off + 4);
        self.asm.str(false, Reg::X5, Reg::SP, g.held_off + 8);
        self.asm.bind(not_lower);
        self.asm.str(false, Reg::XZR, Reg::X19, offsets::ERROR);

        self.asm.bind(ok_err_lbl);
        self.asm.bind(latch_lbl);
        load_gpr(self.asm, Reg::X0, idx_loc, Lane::I32);
        self.asm.add_imm(false, Reg::X0, Reg::X0, 1);
        store_gpr(self.asm, idx_loc, Reg::X0, Lane::I32);
        self.asm.mov_imm32(Reg::X1, g.size);
        self.asm.cmp(false, Reg::X0, Reg::X1);
        self.asm.b_cond(Cond::Lo, hdr_lbl);

        debug_assert!(dst_locs.iter().all(|(l, _)| matches!(l, Loc::Stack(_))));
    }

    fn emit_meet(&mut self, dst: Loc) {
        let g = self.group.expect("Op::Meet in Mode::Group");
        let go_on = self.asm.label();
        self.asm.ldr(false, Reg::X0, Reg::SP, g.held_off);
        self.asm.mov_imm32(Reg::X1, g.size);
        self.asm.cmp(false, Reg::X0, Reg::X1);
        self.asm.b_cond(Cond::Hs, go_on);
        self.asm.ldr(false, Reg::X2, Reg::SP, g.held_off + 4);
        self.asm.ldr(false, Reg::X3, Reg::SP, g.held_off + 8);
        self.asm.str(false, Reg::X2, Reg::X19, offsets::ERROR);
        self.asm.str(false, Reg::X3, Reg::X19, offsets::ERROR_AT);
        self.asm.b(self.epilogue);
        self.asm.bind(go_on);
        self.asm.mov_imm32(Reg::X0, 1);
        store_gpr(self.asm, dst, Reg::X0, Lane::I32);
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

fn collect_types(body: &[Instruction], types: &mut [Type]) {
    for inst in body {
        types[inst.id.0 as usize] = inst.ty;
        inst.op
            .for_each_block(|block| collect_types(&block.body, types));
    }
}

/// Picks the single hottest input view across the entire module to pin into
/// `X21` (entry + all helper functions) whenever `module.manifest.params.is_empty()`.
fn choose_module_pinned_input(module: &Module) -> Option<u32> {
    if !module.manifest.params.is_empty() || module.manifest.inputs.is_empty() {
        return None;
    }
    let n = module.manifest.inputs.len();
    let mut scores = vec![0u32; n];
    fn tally(body: &[Instruction], depth: u32, scores: &mut [u32]) {
        let w = 1u32 << depth.min(4);
        for inst in body {
            match &inst.op {
                Op::At(i, _) | Op::Sample(i) | Op::Part { input: i, .. } => {
                    scores[*i as usize] = scores[*i as usize].saturating_add(w);
                }
                Op::Put(i, _, _) => {
                    scores[*i as usize] = scores[*i as usize].saturating_add(w.saturating_mul(2));
                }
                _ => {}
            }
            let next_depth = if matches!(
                inst.op,
                Op::Loop { .. } | Op::Each { .. } | Op::Lanes { .. }
            ) {
                depth.saturating_add(1)
            } else {
                depth
            };
            inst.op
                .for_each_block(|b| tally(&b.body, next_depth, scores));
        }
    }
    tally(&module.entry.body, 0, &mut scores);
    for f in &module.functions {
        tally(&f.body, 1, &mut scores);
    }
    for (i, port) in module.manifest.inputs.iter().enumerate() {
        if module.manifest.memories.contains(&port.name) {
            scores[i] = scores[i].saturating_mul(2);
        }
    }
    scores
        .iter()
        .enumerate()
        .max_by_key(|&(_, &s)| s)
        .filter(|&(_, &s)| s >= 4)
        .map(|(i, _)| i as u32)
}

#[allow(clippy::too_many_arguments)]
fn collect_weighted_input_accesses(
    body: &[Instruction],
    types: &[Type],
    depth: u32,
    weights: &mut [u32],
    put_weights: &mut [u32],
    sample_inputs: &mut HashSet<u32>,
    float_at: &mut HashSet<u32>,
    count_inputs: &mut HashSet<u32>,
    int_at: &mut HashSet<u32>,
) {
    let w = 1u32 << depth.min(4);
    for inst in body {
        match &inst.op {
            Op::At(i, addr) => {
                weights[*i as usize] = weights[*i as usize].saturating_add(w);
                if types[addr.0 as usize] == Type::Int {
                    int_at.insert(*i);
                } else {
                    float_at.insert(*i);
                }
            }
            Op::Part { input: i, at, .. } => {
                weights[*i as usize] = weights[*i as usize].saturating_add(w);
                match at {
                    None => {
                        sample_inputs.insert(*i);
                    }
                    Some(addr) if types[addr.0 as usize] == Type::Int => {
                        int_at.insert(*i);
                    }
                    Some(_) => {
                        float_at.insert(*i);
                    }
                }
            }
            Op::Sample(i) => {
                weights[*i as usize] = weights[*i as usize].saturating_add(w);
                sample_inputs.insert(*i);
            }
            Op::Put(i, _, _) => {
                weights[*i as usize] = weights[*i as usize].saturating_add(w);
                put_weights[*i as usize] = put_weights[*i as usize].saturating_add(w);
            }
            Op::Count(i) => {
                weights[*i as usize] = weights[*i as usize].saturating_add(1);
                count_inputs.insert(*i);
            }
            Op::Size(i) => {
                weights[*i as usize] = weights[*i as usize].saturating_add(1);
            }
            _ => {}
        }
        let next_depth = if matches!(
            inst.op,
            Op::Loop { .. } | Op::Each { .. } | Op::Lanes { .. }
        ) {
            depth.saturating_add(1)
        } else {
            depth
        };
        inst.op.for_each_block(|b| {
            collect_weighted_input_accesses(
                &b.body,
                types,
                next_depth,
                weights,
                put_weights,
                sample_inputs,
                float_at,
                count_inputs,
                int_at,
            )
        });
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

fn function_needs_scratch(module: &Module, body: &[Instruction]) -> bool {
    for inst in body {
        match &inst.op {
            Op::AtLinear(..) | Op::AtFiltered { .. } | Op::Emit(..) => return true,
            Op::Put(i, ..) => {
                let port = &module.manifest.inputs[*i as usize];
                let is_memory = module.manifest.memories.contains(&port.name);
                let enc = port_encoding(module, *i);
                let inline_wide = port.ty.schema.is_wide() && !holds_wide(module, inst.ty);
                let inline_narrow = matches!(
                    enc,
                    Encoding::U8 | Encoding::I8 | Encoding::U16 | Encoding::I16
                ) && inst.ty.is_int_kind();
                if !(is_memory && (inline_wide || inline_narrow)) {
                    return true;
                }
            }
            Op::Sample(i) | Op::At(i, _) | Op::Part { input: i, .. }
                if port_encoding(module, *i) == Encoding::F16 =>
            {
                return true;
            }
            _ => {}
        }
        if inst
            .op
            .any_block(|b| function_needs_scratch(module, &b.body))
        {
            return true;
        }
    }
    false
}

fn collect_read_inputs(body: &[Instruction], out: &mut HashSet<u32>) {
    for inst in body {
        match &inst.op {
            Op::Sample(i)
            | Op::At(i, _)
            | Op::Count(i)
            | Op::Size(i)
            | Op::Part { input: i, .. } => {
                out.insert(*i);
            }
            _ => {}
        }
        inst.op
            .for_each_block(|b| collect_read_inputs(&b.body, out));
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
                let mut g = 2u32;
                let mut f = 0u32;
                let mut ovf = 0u32;
                for &arg_ty in &func.args {
                    for lane in layout::lanes(module, arg_ty) {
                        if lane.is_float() {
                            if f < 8 {
                                f += 1;
                            } else {
                                if lane.is_wide() {
                                    ovf = (ovf + 7) & !7;
                                }
                                ovf += lane.bytes();
                            }
                        } else if g < 8 {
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

/// Checks whether a port uses a uniform narrow encoding (`U8`/`I8`/`U16`/`I16`/`Unorm8`/`Unorm16`/`Snorm8`/`F16`).
pub(crate) fn port_encoding(module: &Module, input: u32) -> Encoding {
    module.manifest.inputs[input as usize]
        .ty
        .schema
        .uniform_encoding()
        .unwrap_or(Encoding::Word)
}
