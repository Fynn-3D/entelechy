//! Instructions to WGSL statements, one value a line, per function.

use super::*;

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_function(
    out: &mut String,
    module: &Module,
    function: &Function,
    safety: &entelechy_ir::proof::FunctionSafety,
    name: &str,
    entry: bool,
    packed: &[Vec<usize>],
    textured: &[usize],
    longs: Longs,
    subgroup_group: bool,
    shader_f16: bool,
    module_can_fail: bool,
    outline: &OutlineInfo,
) -> usize {
    let args = if entry && module.manifest.mode == Mode::Scan {
        format!(
            "coord: vec3<f32>, element: u32, carried: {}",
            wgsl_type(module.manifest.outputs[0].element())
        )
    } else if entry {
        "coord: vec3<f32>, element: u32".to_owned()
    } else {
        function
            .args
            .iter()
            .enumerate()
            .map(|(index, ty)| format!("a{index}: {}", wgsl_type(*ty)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    // Emit the function into a temporary buffer so any module-scope `const`
    // lookup tables collected during lowering are placed immediately above
    // this function before its body.
    let mut fn_buf = String::new();
    let mut luts = String::new();
    // A map's or a group's entry with several outputs stores each one
    // itself.
    let stores = entry && written_outputs(module) > 1;
    if stores {
        let _ = writeln!(fn_buf, "fn {name}({args}) {{");
    } else {
        let ret = function.result_type();
        let _ = writeln!(fn_buf, "fn {name}({args}) -> {} {{", wgsl_type(ret));
    }
    let mut types = std::collections::HashMap::new();
    let mut const_f32s = std::collections::HashMap::new();
    let mut const_safe_div = std::collections::HashSet::new();
    let mut const_nonzero_int = std::collections::HashSet::new();
    let mut const_vals = std::collections::HashMap::new();
    let mut float_facts = std::collections::HashMap::new();
    types_and_consts_in(
        module,
        &function.body,
        &mut types,
        &mut const_f32s,
        &mut const_safe_div,
        &mut const_nonzero_int,
        &mut const_vals,
        &mut float_facts,
    );
    let total_uses = if outline.is_enabled() {
        count_function_uses(function)
    } else {
        std::collections::HashMap::new()
    };
    let mut emitter = Emitter {
        types,
        const_f32s,
        const_safe_div,
        const_nonzero_int,
        const_vals,
        float_facts,
        out: &mut fn_buf,
        luts: &mut luts,
        fn_name: name,
        const_match_tables: 0,
        module,
        function,
        safety,
        packed,
        textured,
        loops: Vec::new(),
        pairs: longs == Longs::Pairs,
        group_look: false,
        subgroup_group,
        shader_f16,
        module_can_fail,
        outline,
        total_uses,
        next_batch: 0,
    };
    emitter.instructions(&function.body, 1);
    let const_match_tables = emitter.const_match_tables;
    if stores {
        // A group's lanes past the domain's end store nothing.
        let group = matches!(module.manifest.mode, Mode::Group { .. });
        let indent = if group {
            let _ = writeln!(fn_buf, "    if (group_inside) {{");
            "        "
        } else {
            "    "
        };
        for (k, result) in function.results.iter().enumerate() {
            let _ = writeln!(fn_buf, "{indent}store_out{k}(element, v{});", result.0);
        }
        if group {
            let _ = writeln!(fn_buf, "    }}");
        }
    } else {
        let _ = writeln!(fn_buf, "    return v{};", function.results[0].0);
    }
    let _ = writeln!(fn_buf, "}}");
    if !luts.is_empty() {
        out.push_str(&luts);
    }
    out.push_str(&fn_buf);
    const_match_tables
}

/// Whether a block is short plain arithmetic, cheaper computed than
/// branched around: no loop, switch, call, write, or failing operation.
/// Zero-cost structural ops (`Const`, `Arg`, `Extract`, `Construct`, etc.) do
/// not consume the ALU budget, nested pure `Op::If` chains stay branchless,
/// and memory/filtered reads carry high cost so load-heavy arms remain guarded.
pub(crate) fn speculable(block: &Block) -> bool {
    let mut nodes = 0usize;
    speculable_cost(block, &mut nodes).is_some_and(|cost| cost <= 16)
}

fn speculable_cost(block: &Block, nodes: &mut usize) -> Option<usize> {
    let mut cost = 0usize;
    for instruction in &block.body {
        *nodes += 1;
        if *nodes > 48 {
            return None;
        }
        // A failing arm runs only when taken, so failures match the reference.
        if fails(&instruction.op, instruction.ty) {
            return None;
        }
        match &instruction.op {
            Op::Loop { .. }
            | Op::Each { .. }
            | Op::Match { .. }
            | Op::Put(..)
            | Op::Emit(_)
            | Op::Call(..)
            | Op::Spend(_)
            | Op::Look
            | Op::Exchange(..)
            | Op::Lanes { .. }
            | Op::Meet(_) => return None,
            Op::If {
                then, otherwise, ..
            } => {
                if !selectable(instruction.ty) {
                    return None;
                }
                cost += 1;
                cost += speculable_cost(then, nodes)?;
                cost += speculable_cost(otherwise, nodes)?;
            }
            Op::Const(_)
            | Op::Arg(_)
            | Op::Extract(..)
            | Op::Construct(_)
            | Op::Carried
            | Op::Index
            | Op::Coord
            | Op::Domain
            | Op::Time
            | Op::Clock
            | Op::Rate
            | Op::Queued
            | Op::Pointer
            | Op::Wheel
            | Op::Pads
            | Op::Window
            | Op::Scale
            | Op::Element
            | Op::Count(_)
            | Op::Size(_)
            | Op::Lane => {}
            Op::AtLinear(..) | Op::AtFiltered { .. } => return None,
            Op::Sample(_) | Op::At(..) | Op::Part { .. } => {
                cost += 8;
            }
            Op::Param(_)
            | Op::Unary(..)
            | Op::Binary(..)
            | Op::Subscript(..)
            | Op::Intrinsic(..)
            | Op::PointerDown
            | Op::Button(_)
            | Op::Stick(_)
            | Op::Key(_)
            | Op::Typed(_) => {
                cost += 1;
            }
        }
        if cost > 16 {
            return None;
        }
    }
    Some(cost)
}

/// If every control-flow exit of `block` yields the result of calling the same
/// helper function `callee`, returns `Some(callee)`.
fn tail_call_callee(block: &Block) -> Option<u32> {
    let last = block.body.last()?;
    if last.id != block.result {
        return None;
    }
    match &last.op {
        Op::Call(callee, _) => Some(*callee),
        Op::If {
            then, otherwise, ..
        } => {
            let a = tail_call_callee(then)?;
            let b = tail_call_callee(otherwise)?;
            (a == b).then_some(a)
        }
        Op::Match {
            arms, otherwise, ..
        } if !arms.is_empty() => {
            let first = tail_call_callee(otherwise)?;
            arms.iter()
                .all(|(_, arm)| tail_call_callee(arm) == Some(first))
                .then_some(first)
        }
        _ => None,
    }
}

/// The checked helper suffix for an integer type: `i32`, `i32x2`, `i64x3`.
pub(crate) fn checked_name(ty: Type) -> String {
    let base = if ty.is_64bit() { "i64" } else { "i32" };
    match ty.lanes() {
        Some((n, _)) => format!("{base}x{n}"),
        None => base.to_owned(),
    }
}

/// Whether `select` takes the type: a 32-bit scalar or vector.
pub(crate) fn selectable(ty: Type) -> bool {
    matches!(ty, Type::Scalar(_) | Type::Vector(..)) && !ty.is_64bit()
}

/// The most elements an `each` writes each at a place named in the
/// source; a longer one writes at the counter's place.
const WRITTEN_PLACES: u32 = 64;

pub(crate) struct Emitter<'a> {
    out: &'a mut String,
    luts: &'a mut String,
    fn_name: &'a str,
    const_match_tables: usize,
    module: &'a Module,
    function: &'a Function,
    safety: &'a entelechy_ir::proof::FunctionSafety,
    /// The input groups read from packed storage buffers.
    packed: &'a [Vec<usize>],
    /// Inputs bound as hardware 2D/3D textures.
    textured: &'a [usize],
    /// The enclosing loops and eaches, innermost last: each its id and
    /// whether it carries a value (an each does not).
    loops: Vec<(ValueId, bool)>,
    /// Every value's type by id, gathered once.
    types: std::collections::HashMap<u32, Type>,
    /// Per-lane constant float values by id (`([lanes], lane_count)`), for exact
    /// constant-bound `min`/`max`/`clamp`/`step` and constant-exponent `pow` fast paths.
    const_f32s: std::collections::HashMap<u32, ([f32; 4], u8)>,
    /// Constant 32-bit integer (or integer-vector) values whose lanes are all
    /// neither `0` nor `-1`, so signed division and remainder cannot fail.
    const_safe_div: std::collections::HashSet<u32>,
    /// Constant non-zero 32-bit integer values, so unsigned `udiv`/`urem` cannot fail.
    const_nonzero_int: std::collections::HashSet<u32>,
    /// Compile-time constant scalar/vector values by id, for pure-constant
    /// `Op::Match` lookup table lowering.
    const_vals: std::collections::HashMap<u32, Value>,
    /// Bit-level sound IEEE-754 float facts (`FF_*` flags) that hold even under
    /// adversarial `NaN`/`±Inf` float inputs and parameters.
    float_facts: std::collections::HashMap<u32, u8>,
    /// Whether a Long is a pair of words, every operation on it a helper
    /// (`LONG_PAIR_HELPERS`).
    pairs: bool,
    /// Whether a look emitted now is one a group's lanes meet at: the one
    /// in the `until` of a loop holding an exchange, which every lane
    /// reaches alike and which stops them all together once one has
    /// failed.
    group_look: bool,
    /// Whether this `group N` entry exchanges values register-to-register via
    /// `subgroupShuffle` instead of workgroup shared memory.
    subgroup_group: bool,
    /// Whether native `SHADER_F16` `array<f16>` storage bindings are active.
    shader_f16: bool,
    /// Whether any instruction in this module can fail (`can_fail_with_safety`).
    module_can_fail: bool,
    /// Per-module multi-call outlining metadata for heavy flattened shaders.
    outline: &'a OutlineInfo,
    /// Total uses per `ValueId` in `function` (populated only when outlining).
    total_uses: std::collections::HashMap<u32, usize>,
    /// Monotonic batch counter within `function` for unique WGSL local names.
    next_batch: u32,
}

/// Whether `body` holds an exchange, in nested blocks too.
pub(crate) fn meets(body: &[Instruction]) -> bool {
    body.iter().any(|instruction| {
        matches!(instruction.op, Op::Exchange(..))
            || instruction
                .op
                .blocks()
                .iter()
                .any(|block| meets(&block.body))
    })
}

/// Bit-level sound IEEE-754 float domain flags (valid even when raw `f32`/`f16`
/// inputs and parameters carry arbitrary `NaN` or `±Inf` bit patterns).
const FF_NON_NAN: u8 = 1 << 0;
const FF_FINITE: u8 = 1 << 1;
const FF_POS: u8 = 1 << 2;
const FF_NON_NEG: u8 = 1 << 3;
const FF_IN_I32: u8 = 1 << 4;

fn f32_lanes_facts(lanes: &[f32]) -> u8 {
    if !lanes.iter().all(|f| !f.is_nan()) {
        return 0;
    }
    let mut flags = FF_NON_NAN;
    if lanes.iter().all(|f| f.is_finite()) {
        flags |= FF_FINITE;
        if lanes
            .iter()
            .all(|f| (-2_147_483_648.0f32..=2_147_483_520.0f32).contains(f))
        {
            flags |= FF_IN_I32;
        }
    }
    if lanes.iter().all(|f| *f > 0.0) {
        flags |= FF_POS | FF_NON_NEG;
    } else if lanes
        .iter()
        .all(|f| *f >= 0.0 && f.to_bits() != (-0.0f32).to_bits())
    {
        flags |= FF_NON_NEG;
    }
    flags
}

fn const_f32_lanes(
    const_f32s: &std::collections::HashMap<u32, ([f32; 4], u8)>,
    id: ValueId,
    n: usize,
) -> Option<[f32; 4]> {
    let &(lanes, count) = const_f32s.get(&id.0)?;
    if count == 1 {
        Some([lanes[0]; 4])
    } else if count as usize == n {
        Some(lanes)
    } else {
        None
    }
}

/// Every value `body` defines, with its type, constant float lanes (including
/// constant vector constructions), safe constant-divisor properties, and
/// bit-level sound IEEE-754 float facts, in nested blocks too.
#[allow(clippy::too_many_arguments)]
fn types_and_consts_in(
    module: &Module,
    body: &[entelechy_ir::Instruction],
    types: &mut std::collections::HashMap<u32, Type>,
    const_f32s: &mut std::collections::HashMap<u32, ([f32; 4], u8)>,
    const_safe_div: &mut std::collections::HashSet<u32>,
    const_nonzero_int: &mut std::collections::HashSet<u32>,
    const_vals: &mut std::collections::HashMap<u32, Value>,
    float_facts: &mut std::collections::HashMap<u32, u8>,
) {
    let safe_signed = |n: i32| n != 0 && n != -1;
    for instruction in body {
        types.insert(instruction.id.0, instruction.ty);
        if let Some(cv) = eval_const_op(instruction, const_vals) {
            const_vals.insert(instruction.id.0, cv);
        }
        match &instruction.op {
            Op::Const(value) => match *value {
                Value::Float(f) => {
                    const_f32s.insert(instruction.id.0, ([f, f, f, f], 1));
                }
                Value::Vec2([a, b]) => {
                    const_f32s.insert(instruction.id.0, ([a, b, 0.0, 0.0], 2));
                }
                Value::Vec3([a, b, c]) => {
                    const_f32s.insert(instruction.id.0, ([a, b, c, 0.0], 3));
                }
                Value::Vec4(lanes) => {
                    const_f32s.insert(instruction.id.0, (lanes, 4));
                }
                Value::Int(n) => {
                    if n != 0 {
                        const_nonzero_int.insert(instruction.id.0);
                    }
                    if safe_signed(n) {
                        const_safe_div.insert(instruction.id.0);
                    }
                }
                Value::IVec2(lanes) if lanes.into_iter().all(safe_signed) => {
                    const_safe_div.insert(instruction.id.0);
                }
                Value::IVec3(lanes) if lanes.into_iter().all(safe_signed) => {
                    const_safe_div.insert(instruction.id.0);
                }
                Value::IVec4(lanes) if lanes.into_iter().all(safe_signed) => {
                    const_safe_div.insert(instruction.id.0);
                }
                _ => {}
            },
            Op::Construct(parts) if float_lanes(instruction.ty) => {
                let mut lanes = [0.0f32; 4];
                let mut count = 0usize;
                let mut all_const = true;
                for part in parts {
                    if let Some(&(p_lanes, p_count)) = const_f32s.get(&part.0) {
                        let n = p_count as usize;
                        if count + n <= 4 {
                            lanes[count..count + n].copy_from_slice(&p_lanes[..n]);
                            count += n;
                        } else {
                            all_const = false;
                            break;
                        }
                    } else {
                        all_const = false;
                        break;
                    }
                }
                if all_const && count == usize::from(instruction.ty.components().unwrap_or(1)) {
                    const_f32s.insert(instruction.id.0, (lanes, count as u8));
                }
            }
            _ => {}
        }
        // Recurse into nested blocks first so `If`/`Match` arm yields have
        // their float facts populated before computing the enclosing op's facts.
        for block in instruction.op.blocks() {
            types_and_consts_in(
                module,
                &block.body,
                types,
                const_f32s,
                const_safe_div,
                const_nonzero_int,
                const_vals,
                float_facts,
            );
        }
        if float_lanes(instruction.ty) {
            let n = usize::from(instruction.ty.components().unwrap_or(1));
            let get_ff = |id: ValueId| float_facts.get(&id.0).copied().unwrap_or(0);
            let ff = if let Some(&(lanes, count)) = const_f32s.get(&instruction.id.0) {
                f32_lanes_facts(&lanes[..usize::from(count)])
            } else {
                match &instruction.op {
                    Op::Coord | Op::Domain | Op::Size(_) | Op::Window | Op::Scale => {
                        FF_NON_NAN | FF_FINITE | FF_NON_NEG
                    }
                    Op::Sample(i)
                    | Op::At(i, _)
                    | Op::AtLinear(i, _)
                    | Op::AtFiltered { input: i, .. } => {
                        match module
                            .manifest
                            .inputs
                            .get(*i as usize)
                            .and_then(|p| p.ty.schema.uniform_encoding())
                        {
                            Some(
                                Encoding::Unorm8 | Encoding::Unorm16 | Encoding::U8 | Encoding::U16,
                            ) => FF_NON_NAN | FF_FINITE | FF_NON_NEG | FF_IN_I32,
                            Some(Encoding::Snorm8 | Encoding::I8 | Encoding::I16) => {
                                FF_NON_NAN | FF_FINITE | FF_IN_I32
                            }
                            _ => 0,
                        }
                    }
                    Op::Unary(UnaryOp::Neg, a) => get_ff(*a) & (FF_NON_NAN | FF_FINITE),
                    Op::Binary(op, a, b) => {
                        let fa = get_ff(*a);
                        let fb = get_ff(*b);
                        match op {
                            BinaryOp::Add => {
                                let mut f = if (fa & fb & FF_FINITE) != 0 {
                                    FF_NON_NAN
                                } else {
                                    0
                                };
                                if (fa & fb & FF_NON_NEG) != 0 {
                                    f |= FF_NON_NAN | FF_NON_NEG;
                                    if ((fa | fb) & FF_POS) != 0 {
                                        f |= FF_POS;
                                    }
                                }
                                f
                            }
                            BinaryOp::Sub => {
                                if (fa & fb & FF_FINITE) != 0 {
                                    FF_NON_NAN
                                } else {
                                    0
                                }
                            }
                            BinaryOp::Mul => {
                                let mut f = if (fa & fb & FF_FINITE) != 0 {
                                    FF_NON_NAN
                                } else {
                                    0
                                };
                                if (fa & fb & FF_POS) != 0 {
                                    f |= FF_NON_NAN | FF_POS | FF_NON_NEG;
                                } else if (fa & fb & FF_FINITE) != 0 && (fa & fb & FF_NON_NEG) != 0
                                {
                                    f |= FF_NON_NEG;
                                }
                                f
                            }
                            _ => 0,
                        }
                    }
                    Op::Construct(parts) => parts.iter().fold(
                        FF_NON_NAN | FF_FINITE | FF_POS | FF_NON_NEG | FF_IN_I32,
                        |acc, p| acc & get_ff(*p),
                    ),
                    Op::Extract(src, _) => get_ff(*src),
                    Op::If {
                        then, otherwise, ..
                    } => get_ff(then.result) & get_ff(otherwise.result),
                    Op::Match {
                        arms, otherwise, ..
                    } => arms.iter().fold(get_ff(otherwise.result), |acc, (_, b)| {
                        acc & get_ff(b.result)
                    }),
                    Op::Intrinsic(intr, args) => match (intr, args.as_slice()) {
                        (Intrinsic::StopGrad, [a]) => get_ff(*a),
                        (Intrinsic::Step | Intrinsic::Smoothstep, _) => {
                            FF_NON_NAN | FF_FINITE | FF_NON_NEG | FF_IN_I32
                        }
                        (Intrinsic::ToFloat, [a]) => match types.get(&a.0).copied() {
                            Some(Type::Bool) => FF_NON_NAN | FF_FINITE | FF_NON_NEG | FF_IN_I32,
                            Some(ty) if ty.is_int_kind() => FF_NON_NAN | FF_FINITE,
                            _ => 0,
                        },
                        (Intrinsic::Abs, [a]) => {
                            let fa = get_ff(*a);
                            if (fa & FF_NON_NAN) != 0 {
                                FF_NON_NAN | FF_NON_NEG | (fa & (FF_FINITE | FF_POS))
                            } else {
                                0
                            }
                        }
                        (Intrinsic::Exp | Intrinsic::Exp2, [a]) => {
                            if (get_ff(*a) & FF_NON_NAN) != 0 {
                                FF_NON_NAN | FF_NON_NEG
                            } else {
                                0
                            }
                        }
                        (Intrinsic::Tanh | Intrinsic::Atan, [a]) => {
                            if (get_ff(*a) & FF_NON_NAN) != 0 {
                                FF_NON_NAN | FF_FINITE | FF_IN_I32
                            } else {
                                0
                            }
                        }
                        (Intrinsic::Sin | Intrinsic::Cos, [a]) => {
                            if (get_ff(*a) & FF_FINITE) != 0 {
                                FF_NON_NAN | FF_FINITE | FF_IN_I32
                            } else {
                                0
                            }
                        }
                        (
                            Intrinsic::Floor
                            | Intrinsic::Ceil
                            | Intrinsic::Round
                            | Intrinsic::Trunc,
                            [a],
                        ) => get_ff(*a) & (FF_NON_NAN | FF_FINITE | FF_IN_I32),
                        (Intrinsic::Sqrt, [a]) => {
                            let fa = get_ff(*a);
                            if (fa & FF_NON_NEG) != 0 {
                                FF_NON_NAN | FF_NON_NEG | (fa & (FF_FINITE | FF_POS | FF_IN_I32))
                            } else {
                                0
                            }
                        }
                        (Intrinsic::Max, [a, b]) => {
                            let fa = get_ff(*a);
                            let fb = get_ff(*b);
                            let mut f = (fa & fb) & (FF_NON_NAN | FF_FINITE | FF_IN_I32);
                            if ((fa & fb) & FF_NON_NAN) != 0 && ((fa | fb) & FF_POS) != 0 {
                                f |= FF_POS | FF_NON_NEG;
                            } else if ((fa & fb) & FF_NON_NAN) != 0 && ((fa | fb) & FF_NON_NEG) != 0
                            {
                                f |= FF_NON_NEG;
                            }
                            for c_id in [*a, *b] {
                                if let Some(lanes) = const_f32_lanes(const_f32s, c_id, n) {
                                    let cf = f32_lanes_facts(&lanes[..n]);
                                    if (cf & FF_NON_NAN) != 0 {
                                        f |= FF_NON_NAN | (cf & (FF_POS | FF_NON_NEG));
                                    }
                                }
                            }
                            f
                        }
                        (Intrinsic::Min, [a, b]) => {
                            let fa = get_ff(*a);
                            let fb = get_ff(*b);
                            let mut f = (fa & fb)
                                & (FF_NON_NAN | FF_FINITE | FF_POS | FF_NON_NEG | FF_IN_I32);
                            for c_id in [*a, *b] {
                                if let Some(lanes) = const_f32_lanes(const_f32s, c_id, n) {
                                    let cf = f32_lanes_facts(&lanes[..n]);
                                    if (cf & FF_NON_NAN) != 0 {
                                        f |= FF_NON_NAN;
                                    }
                                }
                            }
                            f
                        }
                        (Intrinsic::Clamp, [_, lo, hi]) => {
                            if let (Some(lo_l), Some(hi_l)) = (
                                const_f32_lanes(const_f32s, *lo, n),
                                const_f32_lanes(const_f32s, *hi, n),
                            ) && (0..n).all(|k| {
                                !lo_l[k].is_nan() && !hi_l[k].is_nan() && lo_l[k] <= hi_l[k]
                            }) {
                                let lo_f = f32_lanes_facts(&lo_l[..n]);
                                let hi_f = f32_lanes_facts(&hi_l[..n]);
                                FF_NON_NAN
                                    | (lo_f & (FF_POS | FF_NON_NEG))
                                    | (lo_f & hi_f & (FF_FINITE | FF_IN_I32))
                            } else {
                                0
                            }
                        }
                        (Intrinsic::Fma, [a, b, c]) => {
                            if (get_ff(*a) & get_ff(*b) & get_ff(*c) & FF_FINITE) != 0 {
                                FF_NON_NAN
                            } else {
                                0
                            }
                        }
                        (Intrinsic::Mix, [a, b, t]) => {
                            if (get_ff(*a) & get_ff(*b) & get_ff(*t) & FF_FINITE) != 0 {
                                FF_NON_NAN
                            } else {
                                0
                            }
                        }
                        _ => 0,
                    },
                    _ => 0,
                }
            };
            if ff != 0 {
                float_facts.insert(instruction.id.0, ff);
            }
        }
    }
}

/// Evaluates a single pure constant 32-bit scalar/vector instruction for
/// WGSL `const` lookup table lowering. Rejects non-finite floats because
/// WGSL forbids `NaN` / `±Inf` inside `const` array expressions.
fn eval_const_op(
    instruction: &Instruction,
    known: &std::collections::HashMap<u32, Value>,
) -> Option<Value> {
    let finite_val = |v: &Value| -> bool {
        match v {
            Value::Float(f) => f.is_finite(),
            Value::Vec2(a) => a.iter().all(|f| f.is_finite()),
            Value::Vec3(a) => a.iter().all(|f| f.is_finite()),
            Value::Vec4(a) => a.iter().all(|f| f.is_finite()),
            Value::Int(_)
            | Value::Bool(_)
            | Value::IVec2(_)
            | Value::IVec3(_)
            | Value::IVec4(_) => true,
            _ => false,
        }
    };
    match &instruction.op {
        Op::Const(value) if finite_val(value) => Some(value.clone()),
        Op::Construct(parts) => match instruction.ty {
            Type::Vec2 | Type::Vec3 | Type::Vec4 => {
                let mut lanes = Vec::with_capacity(4);
                for part in parts {
                    match known.get(&part.0)? {
                        Value::Float(f) => lanes.push(*f),
                        Value::Int(i) => lanes.push(*i as f32),
                        Value::Vec2(a) => lanes.extend_from_slice(a),
                        Value::Vec3(a) => lanes.extend_from_slice(a),
                        _ => return None,
                    }
                }
                if !lanes.iter().all(|f| f.is_finite()) {
                    return None;
                }
                match (instruction.ty, lanes.as_slice()) {
                    (Type::Vec2, &[a, b]) => Some(Value::Vec2([a, b])),
                    (Type::Vec3, &[a, b, c]) => Some(Value::Vec3([a, b, c])),
                    (Type::Vec4, &[a, b, c, d]) => Some(Value::Vec4([a, b, c, d])),
                    _ => None,
                }
            }
            Type::IVec2 | Type::IVec3 | Type::IVec4 => {
                let mut lanes = Vec::with_capacity(4);
                for part in parts {
                    match known.get(&part.0)? {
                        Value::Int(i) => lanes.push(*i),
                        Value::IVec2(a) => lanes.extend_from_slice(a),
                        Value::IVec3(a) => lanes.extend_from_slice(a),
                        _ => return None,
                    }
                }
                match (instruction.ty, lanes.as_slice()) {
                    (Type::IVec2, &[a, b]) => Some(Value::IVec2([a, b])),
                    (Type::IVec3, &[a, b, c]) => Some(Value::IVec3([a, b, c])),
                    (Type::IVec4, &[a, b, c, d]) => Some(Value::IVec4([a, b, c, d])),
                    _ => None,
                }
            }
            _ => None,
        },
        Op::Unary(UnaryOp::Neg, a) => match known.get(&a.0)? {
            Value::Int(i) => i.checked_neg().map(Value::Int),
            Value::Float(f) if f.is_finite() => Some(Value::Float(-*f)),
            Value::Vec2([x, y]) => Some(Value::Vec2([-*x, -*y])),
            Value::Vec3([x, y, z]) => Some(Value::Vec3([-*x, -*y, -*z])),
            Value::Vec4([x, y, z, w]) => Some(Value::Vec4([-*x, -*y, -*z, -*w])),
            Value::IVec2([x, y]) => Some(Value::IVec2([x.checked_neg()?, y.checked_neg()?])),
            Value::IVec3([x, y, z]) => Some(Value::IVec3([
                x.checked_neg()?,
                y.checked_neg()?,
                z.checked_neg()?,
            ])),
            Value::IVec4([x, y, z, w]) => Some(Value::IVec4([
                x.checked_neg()?,
                y.checked_neg()?,
                z.checked_neg()?,
                w.checked_neg()?,
            ])),
            _ => None,
        },
        _ => None,
    }
}

/// Evaluates a pure-constant dense `Op::Match` into `(lo, span, entries)` with
/// `otherwise` filling gaps and the trailing sentinel slot `entries[span]`.
fn wgsl_const_match_table(
    ty: Type,
    arms: &[(Vec<i32>, Block)],
    otherwise: &Block,
    outer_consts: &std::collections::HashMap<u32, Value>,
) -> Option<(i32, usize, Vec<Value>)> {
    let max_span: i64 = match ty {
        Type::Int | Type::Float | Type::Bool => 256,
        Type::Vec2 | Type::Vec3 | Type::Vec4 | Type::IVec2 | Type::IVec3 | Type::IVec4 => 128,
        _ => return None,
    };
    let all: Vec<(i32, usize)> = arms
        .iter()
        .enumerate()
        .flat_map(|(idx, (vals, _))| vals.iter().map(move |v| (*v, idx)))
        .collect();
    if all.len() < 3 {
        return None;
    }
    let (lo, hi) = all
        .iter()
        .fold(None, |bounds: Option<(i32, i32)>, (v, _)| {
            Some(bounds.map_or((*v, *v), |(lo, hi)| (lo.min(*v), hi.max(*v))))
        })?;
    let span_i64 = hi as i64 - lo as i64 + 1;
    if !(3..=max_span).contains(&span_i64) {
        return None;
    }
    let span = span_i64 as usize;
    if span > all.len() * 4 + 16 {
        return None;
    }
    let eval_arm = |block: &Block| -> Option<Value> {
        let mut locals = std::collections::HashMap::new();
        for inst in &block.body {
            // Look up operands in locals first, falling back to outer constants.
            let combined_get = |id: u32| locals.get(&id).or_else(|| outer_consts.get(&id));
            let val = match &inst.op {
                Op::Const(_) => eval_const_op(inst, &locals)?,
                Op::Construct(parts) => {
                    let mut tmp = std::collections::HashMap::new();
                    for p in parts {
                        tmp.insert(p.0, combined_get(p.0)?.clone());
                    }
                    eval_const_op(inst, &tmp)?
                }
                Op::Unary(UnaryOp::Neg, a) => {
                    let mut tmp = std::collections::HashMap::new();
                    tmp.insert(a.0, combined_get(a.0)?.clone());
                    eval_const_op(inst, &tmp)?
                }
                _ => return None,
            };
            locals.insert(inst.id.0, val);
        }
        locals
            .get(&block.result.0)
            .or_else(|| outer_consts.get(&block.result.0))
            .cloned()
    };
    let default_val = eval_arm(otherwise)?;
    let mut arm_vals = Vec::with_capacity(arms.len());
    for (_, arm) in arms {
        arm_vals.push(eval_arm(arm)?);
    }
    let mut entries = vec![default_val; span + 1];
    for (v, arm_idx) in &all {
        let slot = (*v as i64 - lo as i64) as usize;
        entries[slot] = arm_vals[*arm_idx].clone();
    }
    Some((lo, span, entries))
}

/// Whether `ty` contains a `Bool` (directly or inside a struct), which SPIR-V
/// forbids in `Workgroup` storage class and must therefore travel through
/// `var<workgroup>` as packed `u32` words.
pub(crate) fn meet_uses_words(module: &Module, ty: Type) -> bool {
    match ty {
        Type::Scalar(Scalar::Bool) => true,
        Type::Struct(index) => module.structs[index as usize]
            .fields
            .iter()
            .any(|field| meet_uses_words(module, field.ty)),
        _ => false,
    }
}

/// Flattens `path` (of type `ty`) into `u32` word expressions in field order.
fn meet_store_words(module: &Module, ty: Type, path: &str, out: &mut Vec<String>) {
    match ty {
        Type::Struct(index) => {
            let def = &module.structs[index as usize];
            for (k, field) in def.fields.iter().enumerate() {
                meet_store_words(
                    module,
                    field.ty,
                    &format!("{path}{}", field_path(module, index, k)),
                    out,
                );
            }
        }
        other => {
            for (expr, kind) in scalar_parts(other, path) {
                out.extend(stored_words(kind, &expr));
            }
        }
    }
}

/// The workgroup array a group's lanes meet in for values of `ty`.
pub(crate) fn meet_name(ty: Type) -> String {
    let spelled: String = wgsl_type(ty)
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    format!("meet_{spelled}")
}

impl Emitter<'_> {
    fn line(&mut self, depth: usize, text: &str) {
        let _ = writeln!(self.out, "{}{text}", "    ".repeat(depth));
    }

    fn instructions(&mut self, instructions: &[Instruction], depth: usize) {
        if !self.outline.is_enabled() {
            for instruction in instructions {
                self.instruction(instruction, depth);
            }
            return;
        }
        let mut i = 0;
        while i < instructions.len() {
            if let Some(batch) = find_batch(instructions, i, self.outline, &self.total_uses) {
                self.emit_call_batch(instructions, &batch, depth);
                i = batch.end + 1;
            } else {
                self.instruction(&instructions[i], depth);
                i += 1;
            }
        }
    }

    /// Emits a validated straight-line batch of calls to one helper as an
    /// `OPAQUE_ONE`-bounded loop with a single call site so DXC cannot inline
    /// `K` duplicate copies of the callee into `main()`.
    fn emit_call_batch(&mut self, instructions: &[Instruction], batch: &CallBatch, depth: usize) {
        let b = self.next_batch;
        self.next_batch += 1;
        for &idx in &batch.hoisted {
            self.instruction(&instructions[idx], depth);
        }
        let ret_ty = wgsl_type(batch.ret_ty);
        let count = batch.calls.len();
        for j in 0..count {
            self.line(depth, &format!("var br{b}_{j}: {ret_ty};"));
        }
        self.line(
            depth,
            &format!("for (var bi{b}: i32 = 0; bi{b} < {count}i * i32({OPAQUE_ONE}); bi{b} = bi{b} + 1) {{"),
        );
        let arg_tys = &self.module.functions[batch.callee as usize].args;
        let arg_names: Vec<String> = (0..arg_tys.len())
            .map(|m| {
                let name = format!("ba{b}_{m}");
                self.line(
                    depth + 1,
                    &format!("var {name}: {};", wgsl_type(arg_tys[m])),
                );
                name
            })
            .collect();
        let has_setup = batch.calls.iter().any(|(_, _, setup)| !setup.is_empty());
        if !arg_names.is_empty() || has_setup {
            self.line(depth + 1, &format!("switch (bi{b}) {{"));
            for (j, (_, args, setup)) in batch.calls.iter().enumerate() {
                let case = if j + 1 == count {
                    "default".to_owned()
                } else {
                    format!("case {j}i")
                };
                self.line(depth + 2, &format!("{case}: {{"));
                for &idx in setup {
                    self.instruction(&instructions[idx], depth + 3);
                }
                for (name, arg) in arg_names.iter().zip(args.iter()) {
                    self.line(depth + 3, &format!("{name} = v{};", arg.0));
                }
                self.line(depth + 2, "}");
            }
            self.line(depth + 1, "}");
        }
        self.line(
            depth + 1,
            &format!(
                "let bv{b}: {ret_ty} = {}({});",
                function_name(batch.callee as usize),
                arg_names.join(", ")
            ),
        );
        self.line(depth + 1, &format!("switch (bi{b}) {{"));
        for j in 0..count {
            let case = if j + 1 == count {
                "default".to_owned()
            } else {
                format!("case {j}i")
            };
            self.line(depth + 2, &format!("{case}: {{ br{b}_{j} = bv{b}; }}"));
        }
        self.line(depth + 1, "}");
        self.line(depth, "}");
        for (j, (res_id, _, _)) in batch.calls.iter().enumerate() {
            self.line(depth, &format!("let v{}: {ret_ty} = br{b}_{j};", res_id.0));
        }
        for &idx in &batch.deferred {
            self.instruction(&instructions[idx], depth);
        }
    }

    fn block(&mut self, block: &Block, depth: usize) -> String {
        self.instructions(&block.body, depth);
        format!("v{}", block.result.0)
    }

    /// Declares one temporary `var` per argument of helper `callee` so every
    /// branch of a sunk `if` / `switch` can populate the shared call's inputs.
    fn declare_sunk_args(&mut self, depth: usize, id: u32, callee: u32) -> Vec<String> {
        let mut vars = Vec::new();
        for (k, arg_ty) in self.module.functions[callee as usize]
            .args
            .iter()
            .enumerate()
        {
            let name = format!("c{id}_{k}");
            self.line(depth, &format!("var {name}: {};", wgsl_type(*arg_ty)));
            vars.push(name);
        }
        vars
    }

    /// Emits `block` with its final tail call to the shared callee replaced by
    /// assignments into `arg_vars`, preserving exact evaluation order.
    fn emit_sunk_block(&mut self, block: &Block, depth: usize, arg_vars: &[String]) {
        let (prefix, last) = block.body.split_at(block.body.len() - 1);
        self.instructions(prefix, depth);
        match &last[0].op {
            Op::Call(_, args) => {
                for (var, arg) in arg_vars.iter().zip(args.iter()) {
                    self.line(depth, &format!("{var} = v{};", arg.0));
                }
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                self.emit_sunk_if(*condition, then, otherwise, depth, arg_vars);
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                self.line(depth, &format!("switch (v{}) {{", scrutinee.0));
                for (values, arm) in arms {
                    let selectors = values
                        .iter()
                        .map(|value| format!("{value}i"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    self.line(depth + 1, &format!("case {selectors}: {{"));
                    self.emit_sunk_block(arm, depth + 2, arg_vars);
                    self.line(depth + 1, "}");
                }
                self.line(depth + 1, "default: {");
                self.emit_sunk_block(otherwise, depth + 2, arg_vars);
                self.line(depth + 1, "}");
                self.line(depth, "}");
            }
            _ => unreachable!("tail_call_callee verified every exit is a matching call"),
        }
    }

    fn emit_sunk_if(
        &mut self,
        condition: ValueId,
        then: &Block,
        otherwise: &Block,
        depth: usize,
        arg_vars: &[String],
    ) {
        if let Some((steps, final_arm)) = collect_if_chain(condition, then, otherwise) {
            self.line(depth, "loop {");
            for step in steps {
                self.instructions(step.prelude, depth + 1);
                let cond = if step.invert {
                    format!("!(v{})", step.condition.0)
                } else {
                    format!("v{}", step.condition.0)
                };
                self.line(depth + 1, &format!("if ({cond}) {{"));
                self.emit_sunk_block(step.arm, depth + 2, arg_vars);
                self.line(depth + 2, "break;");
                self.line(depth + 1, "}");
            }
            self.emit_sunk_block(final_arm, depth + 1, arg_vars);
            self.line(depth + 1, "break;");
            self.line(depth, "}");
            return;
        }
        self.line(depth, &format!("if (v{}) {{", condition.0));
        self.emit_sunk_block(then, depth + 1, arg_vars);
        self.line(depth, "} else {");
        self.emit_sunk_block(otherwise, depth + 1, arg_vars);
        self.line(depth, "}");
    }

    fn instruction(&mut self, Instruction { id, ty, op }: &Instruction, depth: usize) {
        let v = |id: &ValueId| format!("v{}", id.0);
        let ty_name = wgsl_type(*ty);
        let expression = match op {
            Op::Const(Value::Long(l)) if self.pairs => {
                let bits = *l as u64;
                format!("vec2<u32>({}u, {}u)", bits as u32, (bits >> 32) as u32)
            }
            Op::Const(value) => literal(value),
            Op::Lane => "i32(group_lane)".to_owned(),
            Op::Exchange(value, lane) => {
                // Every lane writes its own place, all meet, each reads the
                // one it asked for, and all meet again before the places are
                // written anew. A lane that failed since the last exchange
                // says so: from here the group's failure is named, as the
                // reference names it, among the lanes that failed first,
                // and no lane records a later one.
                let size = match self.module.manifest.mode {
                    Mode::Group { size } => size,
                    _ => 1,
                };
                if self.subgroup_group {
                    if self.module_can_fail {
                        self.line(
                            depth,
                            "if (subgroupAny(fail_code != 0u)) { group_failed = true; fail_code = select(fail_code, 4u, fail_code == 0u); }",
                        );
                    }
                    let lane_var = format!("sg_l_{}", id.0);
                    self.line(
                        depth,
                        &format!(
                            "let {lane_var}: u32 = u32((({} % {size}) + {size}) % {size});",
                            v(lane)
                        ),
                    );
                    let shuffled = subgroup_shuffle_expr(
                        self.module,
                        *ty,
                        &v(value),
                        &lane_var,
                        "subgroupShuffle",
                        self.pairs,
                    );
                    self.line(depth, &format!("let v{}: {ty_name} = {shuffled};", id.0));
                    return;
                }
                let meet = meet_name(*ty);
                if meet_uses_words(self.module, *ty) {
                    let mut words = Vec::new();
                    meet_store_words(self.module, *ty, &v(value), &mut words);
                    let stride = words.len();
                    for (k, word) in words.iter().enumerate() {
                        self.line(
                            depth,
                            &format!("{meet}[group_lane * {stride}u + {k}u] = {word};"),
                        );
                    }
                    self.line(depth, "if (fail_code != 0u) { group_failed = 1u; }");
                    self.line(depth, "workgroupBarrier();");
                    self.line(
                        depth,
                        "if (group_failed != 0u) { fail_code = select(fail_code, 4u, fail_code == 0u); }",
                    );
                    let lane_var = format!("wg_l_{}", id.0);
                    self.line(
                        depth,
                        &format!(
                            "let {lane_var}: u32 = u32((({} % {size}) + {size}) % {size});",
                            v(lane)
                        ),
                    );
                    let read_word = |kind: Scalar, k: usize| {
                        let w0 = format!("{meet}[{lane_var} * {stride}u + {k}u]");
                        match kind {
                            Scalar::Float => format!("bitcast<f32>({w0})"),
                            Scalar::Int => format!("bitcast<i32>({w0})"),
                            Scalar::Bool => format!("({w0} != 0u)"),
                            Scalar::Long => {
                                let w1 = format!("{meet}[{lane_var} * {stride}u + {}u]", k + 1);
                                format!("long_of({w0}, {w1})")
                            }
                            other => unreachable!("the GPU refuses a module holding a {other:?}"),
                        }
                    };
                    let (loaded, _) = compose(self.module, *ty, 0, &read_word);
                    self.line(depth, &format!("let v{}: {ty_name} = {loaded};", id.0));
                    self.line(depth, "workgroupBarrier();");
                    return;
                }
                self.line(depth, &format!("{meet}[group_lane] = {};", v(value)));
                self.line(depth, "if (fail_code != 0u) { group_failed = 1u; }");
                self.line(depth, "workgroupBarrier();");
                self.line(
                    depth,
                    "if (group_failed != 0u) { fail_code = select(fail_code, 4u, fail_code == 0u); }",
                );
                self.line(
                    depth,
                    &format!(
                        "let v{}: {ty_name} = {meet}[u32((({} % {size}) + {size}) % {size})];",
                        id.0,
                        v(lane)
                    ),
                );
                self.line(depth, "workgroupBarrier();");
                return;
            }
            Op::Param(index) => {
                // The parameter built from its words in the uniform.
                let (starts, _) = param_slots(self.module);
                let start = starts[*index as usize];
                let ty = self.module.manifest.params[*index as usize].ty;
                let word = |kind: Scalar, k: usize| {
                    let word = format!("params[{}u][{}u]", start + k / 4, k % 4);
                    match kind {
                        Scalar::Float => format!("bitcast<f32>({word})"),
                        Scalar::Int => format!("bitcast<i32>({word})"),
                        Scalar::Bool => format!("({word} != 0u)"),
                        Scalar::Long => {
                            let high = k + 1;
                            let high = format!("params[{}u][{}u]", start + high / 4, high % 4);
                            format!("long_of({word}, {high})")
                        }
                        other => unreachable!("the GPU refuses a module holding a {other:?}"),
                    }
                };
                compose(self.module, ty, 0, &word).0
            }
            Op::Arg(index) => format!("a{index}"),
            // A matrix negates as a scale by -1, which naga supports.
            Op::Unary(UnaryOp::Neg, a) if self.type_of(*a).order().is_some() => {
                format!("({} * -1.0)", v(a))
            }
            // Integer negation records the least integer's overflow unless
            // statically proved free of `i32::MIN` overflow.
            Op::Unary(UnaryOp::Neg, a) if ty.is_int_kind() => {
                if !ty.is_64bit() && self.safety.no_overflow_int.contains(id) {
                    format!("(-{})", v(a))
                } else {
                    format!("neg_{}({})", checked_name(*ty), v(a))
                }
            }
            Op::Unary(UnaryOp::Neg, a) => format!("(-{})", v(a)),
            Op::Unary(UnaryOp::Not, a) => format!("(!{})", v(a)),
            Op::Binary(op, a, b) => {
                let symbol = match op {
                    BinaryOp::Add => "+",
                    BinaryOp::Sub => "-",
                    BinaryOp::Mul => "*",
                    BinaryOp::Div => "/",
                    BinaryOp::Rem => "%",
                    BinaryOp::Less => "<",
                    BinaryOp::LessEqual => "<=",
                    BinaryOp::Greater => ">",
                    BinaryOp::GreaterEqual => ">=",
                    BinaryOp::Equal => "==",
                    BinaryOp::NotEqual => "!=",
                    BinaryOp::And => "&&",
                    BinaryOp::Or => "||",
                    BinaryOp::BitAnd => "&",
                    BinaryOp::BitOr => "|",
                    BinaryOp::BitXor => "^",
                    BinaryOp::Shl => "<<",
                    BinaryOp::Shr => ">>",
                    BinaryOp::Ushr => ">>",
                };
                // Vector equality folds the componentwise comparison.
                let vector = self.type_of(*a).lanes().is_some();
                let matrix = self.type_of(*a).order().map(usize::from);
                // Beside an integer vector, an Int operand widens to it;
                // a shift count is unsigned, masked to the width.
                let int_vector = ty.int_components().is_some();
                let widen = |id: &ValueId| {
                    if self.type_of(*id) == *ty {
                        v(id)
                    } else {
                        format!("{}({})", wgsl_type(*ty), v(id))
                    }
                };
                let count = |id: &ValueId| {
                    let n = ty.int_components().unwrap_or(1);
                    // A scalar count converts, then splats.
                    let unsigned = if self.type_of(*id) == Type::Int {
                        format!("u32({})", v(id))
                    } else {
                        v(id)
                    };
                    format!("(vec{n}<u32>({unsigned}) & vec{n}<u32>(31u))")
                };
                // Long: bit operators widen a scalar beside a vector,
                // shift counts are modulo 64, division and remainder call
                // the preamble.
                let long = self.type_of(*a).scalar() == Some(Type::Long);
                let lanes = ty.lanes().map(|(n, _)| n);
                let count64 = |id: &ValueId| match lanes {
                    // A scalar count converts first, then splats.
                    Some(n) if self.type_of(*id) == Type::Long => {
                        format!("(vec{n}<u32>(u32({})) & vec{n}<u32>(63u))", v(id))
                    }
                    Some(n) => format!("(vec{n}<u32>({}) & vec{n}<u32>(63u))", v(id)),
                    None => format!("(u32({}) & 63u)", v(id)),
                };
                let suffix = match lanes {
                    Some(n) => format!("x{n}"),
                    None => String::new(),
                };
                let unsigned = match lanes {
                    Some(n) => format!("vec{n}<u64>"),
                    None => "u64".to_owned(),
                };
                // Checked integer arithmetic, operands at the result's width.
                let checked = match op {
                    BinaryOp::Add => Some("add"),
                    BinaryOp::Sub => Some("sub"),
                    BinaryOp::Mul => Some("mul"),
                    BinaryOp::Div => Some("div"),
                    BinaryOp::Rem => Some("rem"),
                    _ => None,
                };
                // A Long in pairs: comparisons, shifts and the rest by helper.
                if self.pairs && long {
                    let count = |id: &ValueId| {
                        if self.type_of(*id) == Type::Long {
                            format!("{}.x", v(id))
                        } else {
                            format!("u32({})", v(id))
                        }
                    };
                    let pair = match op {
                        BinaryOp::Less => Some(format!("long_lt({}, {})", v(a), v(b))),
                        BinaryOp::LessEqual => Some(format!("long_le({}, {})", v(a), v(b))),
                        BinaryOp::Greater => Some(format!("long_gt({}, {})", v(a), v(b))),
                        BinaryOp::GreaterEqual => Some(format!("long_ge({}, {})", v(a), v(b))),
                        BinaryOp::Equal => Some(format!("long_eq({}, {})", v(a), v(b))),
                        BinaryOp::NotEqual => Some(format!("(!long_eq({}, {}))", v(a), v(b))),
                        BinaryOp::Shl => Some(format!("shl_i64({}, {})", v(a), count(b))),
                        BinaryOp::Shr => Some(format!("sar_i64({}, {})", v(a), count(b))),
                        BinaryOp::Ushr => Some(format!("shr_ulong({}, {})", v(a), count(b))),
                        _ => None,
                    };
                    if let Some(text) = pair {
                        self.line(depth, &format!("let v{}: {ty_name} = {text};", id.0));
                        return;
                    }
                }
                if let Some(name) = checked
                    && ty.is_int_kind()
                {
                    let safe_ovf = matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul)
                        && !ty.is_64bit()
                        && self.safety.no_overflow_int.contains(id);
                    let safe_div = matches!(op, BinaryOp::Div | BinaryOp::Rem)
                        && !ty.is_64bit()
                        && (self.const_safe_div.contains(&b.0)
                            || self.safety.safe_div_rem.contains(id));
                    if !safe_ovf && !safe_div {
                        let helper = checked_name(*ty);
                        let text = format!("{name}_{helper}({}, {})", widen(a), widen(b));
                        self.line(depth, &format!("let v{}: {ty_name} = {text};", id.0));
                        return;
                    }
                }
                match op {
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul if int_vector => {
                        format!("({} {symbol} {})", widen(a), widen(b))
                    }
                    BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor if long => {
                        format!("({} {symbol} {})", widen(a), widen(b))
                    }
                    BinaryOp::Shl | BinaryOp::Shr if long => {
                        format!("({} {symbol} {})", widen(a), count64(b))
                    }
                    BinaryOp::Ushr if long => format!(
                        "bitcast<{ty_name}>(bitcast<{unsigned}>({}) >> {})",
                        widen(a),
                        count64(b)
                    ),
                    BinaryOp::Div if long => {
                        format!("div_i64{suffix}({}, {})", widen(a), widen(b))
                    }
                    BinaryOp::Rem if long => {
                        format!("rem_i64{suffix}({}, {})", widen(a), widen(b))
                    }
                    BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor if int_vector => {
                        format!("({} {symbol} {})", widen(a), widen(b))
                    }
                    BinaryOp::Shl | BinaryOp::Shr if int_vector => {
                        format!("({} {symbol} {})", widen(a), count(b))
                    }
                    BinaryOp::Ushr if int_vector => {
                        let n = ty.int_components().unwrap_or(1);
                        format!("vec{n}<i32>(vec{n}<u32>({}) >> {})", widen(a), count(b))
                    }
                    BinaryOp::Equal | BinaryOp::NotEqual if matrix.is_some() => {
                        let n = matrix.unwrap_or(0);
                        let same = (0..n)
                            .map(|c| format!("all({}[{c}] == {}[{c}])", v(a), v(b)))
                            .collect::<Vec<_>>()
                            .join(" && ");
                        if *op == BinaryOp::Equal {
                            format!("({same})")
                        } else {
                            format!("(!({same}))")
                        }
                    }
                    BinaryOp::Rem if *ty != Type::Int && !int_vector => {
                        // A Float beside a vector broadcasts.
                        let widen = |id: &ValueId| {
                            if self.type_of(*id) == *ty {
                                v(id)
                            } else {
                                format!("{}({})", wgsl_type(*ty), v(id))
                            }
                        };
                        format!(
                            "fmod_{}({}, {})",
                            ty.components().unwrap_or(1),
                            widen(a),
                            widen(b)
                        )
                    }
                    // `x != x` is `is_nan`, which tests the bits (all-ones
                    // exponent, nonzero mantissa): the shader compiler
                    // assumes no NaNs and folds the float comparison.
                    BinaryOp::NotEqual if a == b && float_lanes(self.type_of(*a)) => {
                        match self.type_of(*a).lanes() {
                            Some((n, _)) => format!("any(is_nan{n}({}))", v(a)),
                            None => format!("is_nan({})", v(a)),
                        }
                    }
                    BinaryOp::Equal if a == b && float_lanes(self.type_of(*a)) => {
                        match self.type_of(*a).lanes() {
                            Some((n, _)) => format!("!any(is_nan{n}({}))", v(a)),
                            None => format!("!is_nan({})", v(a)),
                        }
                    }
                    BinaryOp::Equal if vector => format!("all({} == {})", v(a), v(b)),
                    BinaryOp::NotEqual if vector => format!("any({} != {})", v(a), v(b)),
                    BinaryOp::Shl | BinaryOp::Shr => {
                        format!("({} {symbol} (u32({}) & 31u))", v(a), v(b))
                    }
                    BinaryOp::Ushr => {
                        format!("i32(u32({}) >> (u32({}) & 31u))", v(a), v(b))
                    }
                    // The dividend passes through `whole_*`; see
                    // `OPAQUE_ONE`.
                    BinaryOp::Div | BinaryOp::Rem if *ty == Type::Int || int_vector => {
                        let whole = match ty.int_components() {
                            Some(2) => "whole_v2",
                            Some(3) => "whole_v3",
                            Some(4) => "whole_v4",
                            _ => "whole_i32",
                        };
                        format!("({whole}({}) {symbol} {})", widen(a), widen(b))
                    }
                    // Prevent constant-folding float division by a literal 0.0 into
                    // shader poison under fast-math while preserving exact `-0.0` bits.
                    BinaryOp::Div
                        if float_lanes(*ty)
                            && self
                                .const_f32s
                                .get(&b.0)
                                .is_some_and(|(lanes, n)| lanes[..usize::from(*n)].contains(&0.0)) =>
                    {
                        let one = match self.type_of(*b).lanes() {
                            Some((n, _)) => format!("vec{n}<f32>(1.0)"),
                            None => "1.0".to_owned(),
                        };
                        format!(
                            "({} / select({one}, {}, {OPAQUE_ONE} == 1.0))",
                            v(a),
                            v(b)
                        )
                    }
                    _ => format!("({} {symbol} {})", v(a), v(b)),
                }
            }
            Op::Construct(parts) => format!(
                "{ty_name}({})",
                parts.iter().map(v).collect::<Vec<_>>().join(", ")
            ),
            Op::Extract(source, component) => {
                if let Type::Struct(index) = self.type_of(*source) {
                    format!(
                        "{}{}",
                        v(source),
                        field_path(self.module, index, *component as usize)
                    )
                } else if self.type_of(*source).order().is_some() {
                    format!("{}[{component}]", v(source))
                } else {
                    format!(
                        "{}.{}",
                        v(source),
                        ["x", "y", "z", "w"][*component as usize]
                    )
                }
            }
            Op::Subscript(array, index) => {
                let count = match self.type_of(*array) {
                    Type::Struct(struct_index) => {
                        self.module.structs[struct_index as usize].fields.len()
                    }
                    other => other
                        .order()
                        .or(other.lanes().map(|(n, _)| n))
                        .map_or(1, usize::from),
                };
                if self.safety.in_bounds_subscript.contains(id) {
                    format!("{}[{}]", v(array), v(index))
                } else {
                    format!("{}[clamp({}, 0, {})]", v(array), v(index), count - 1)
                }
            }
            Op::Call(index, args) => format!(
                "{}({})",
                function_name(*index as usize),
                args.iter().map(v).collect::<Vec<_>>().join(", ")
            ),
            Op::Intrinsic(intrinsic, args) => self.intrinsic(*id, depth, *intrinsic, args, *ty),
            // The loop's counter holds the iterations whose body ran.
            Op::Spend(counted) => {
                self.line(depth, &format!("work = work + u32(it{});", counted.0));
                self.line(depth, &format!("let v{}: i32 = it{};", id.0, counted.0));
                return;
            }
            Op::Lanes { .. } | Op::Meet(_) => {
                unreachable!("a device runs a group's lanes together, its entry as written")
            }
            Op::Look => {
                let look = if self.group_look { "group_look" } else { "look" };
                self.line(depth, &format!("let v{}: bool = {look}();", id.0));
                return;
            }
            Op::Emit(pair) => {
                // Combined into the target; the value is the pair.
                self.line(depth, &format!("{}({});", emit_name(*ty), v(pair)));
                self.line(depth, &format!("let v{}: {ty_name} = {};", id.0, v(pair)));
                return;
            }
            Op::Put(input, index, value) => {
                // Stores when the address is inside; the value is `value`.
                self.line(
                    depth,
                    &format!(
                        "if (inside_in{input}({})) {{ store_in{input}(index_in{input}({}), {}); }}",
                        v(index),
                        v(index),
                        v(value)
                    ),
                );
                self.line(depth, &format!("let v{}: {ty_name} = {};", id.0, v(value)));
                return;
            }
            // Two speculable arms are both computed and one is chosen by
            // `select` (32-bit types only: Metal lacks a 64-bit select).
            Op::If {
                condition,
                then,
                otherwise,
            } if speculable(then) && speculable(otherwise) && selectable(*ty) => {
                let chosen = self.block(then, depth);
                let other = self.block(otherwise, depth);
                format!("select({other}, {chosen}, {})", v(condition))
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                if let (Some(a), Some(b)) = (tail_call_callee(then), tail_call_callee(otherwise))
                    && a == b
                {
                    let arg_vars = self.declare_sunk_args(depth, id.0, a);
                    self.emit_sunk_if(*condition, then, otherwise, depth, &arg_vars);
                    self.line(
                        depth,
                        &format!(
                            "let v{}: {ty_name} = {}({});",
                            id.0,
                            function_name(a as usize),
                            arg_vars.join(", ")
                        ),
                    );
                    return;
                }
                self.line(depth, &format!("var v{}: {ty_name};", id.0));
                if let Some((steps, final_arm)) = collect_if_chain(*condition, then, otherwise) {
                    self.line(depth, "loop {");
                    for step in steps {
                        self.instructions(step.prelude, depth + 1);
                        let cond = if step.invert {
                            format!("!(v{})", step.condition.0)
                        } else {
                            format!("v{}", step.condition.0)
                        };
                        self.line(depth + 1, &format!("if ({cond}) {{"));
                        let result = self.block(step.arm, depth + 2);
                        self.line(depth + 2, &format!("v{} = {result};", id.0));
                        self.line(depth + 2, "break;");
                        self.line(depth + 1, "}");
                    }
                    let result = self.block(final_arm, depth + 1);
                    self.line(depth + 1, &format!("v{} = {result};", id.0));
                    self.line(depth + 1, "break;");
                    self.line(depth, "}");
                    return;
                }
                self.line(depth, &format!("if ({}) {{", v(condition)));
                let result = self.block(then, depth + 1);
                self.line(depth + 1, &format!("v{} = {result};", id.0));
                self.line(depth, "} else {");
                let result = self.block(otherwise, depth + 1);
                self.line(depth + 1, &format!("v{} = {result};", id.0));
                self.line(depth, "}");
                return;
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                // Columns-table lowering: a dense pure-constant match compiles
                // to one branchless constant-array lookup with a trailing
                // default sentinel, eliminating Warp divergence and DXIL bloat.
                if let Some((lo, span, entries)) =
                    wgsl_const_match_table(*ty, arms, otherwise, &self.const_vals)
                {
                    let items: Vec<String> = entries.iter().map(literal).collect();
                    // Naga rejects `bitcast<f32>(...)` (used for extreme floats
                    // near `f32::MAX`) inside module-scope `const` expressions.
                    if items.iter().all(|s| !s.contains("bitcast<")) {
                        let lut_name = format!("LUT_{}_m{}", self.fn_name, id.0);
                        let len = span + 1;
                        let _ = writeln!(
                            self.luts,
                            "const {lut_name}: array<{ty_name}, {len}> = array<{ty_name}, {len}>({});",
                            items.join(", ")
                        );
                        let offset = if lo == 0 {
                            format!("bitcast<u32>({})", v(scrutinee))
                        } else {
                            format!("(bitcast<u32>({}) - {}u)", v(scrutinee), lo as u32)
                        };
                        self.line(depth, &format!("let lut_m{} = {lut_name};", id.0));
                        self.line(
                            depth,
                            &format!(
                                "let v{}: {ty_name} = lut_m{}[min({offset}, {span}u)];",
                                id.0, id.0
                            ),
                        );
                        self.const_match_tables += 1;
                        return;
                    }
                }
                if !arms.is_empty()
                    && let Some(callee) = tail_call_callee(otherwise)
                    && arms
                        .iter()
                        .all(|(_, arm)| tail_call_callee(arm) == Some(callee))
                {
                    let arg_vars = self.declare_sunk_args(depth, id.0, callee);
                    self.line(depth, &format!("switch ({}) {{", v(scrutinee)));
                    for (values, block) in arms {
                        let selectors = values
                            .iter()
                            .map(|value| format!("{value}i"))
                            .collect::<Vec<_>>()
                            .join(", ");
                        self.line(depth + 1, &format!("case {selectors}: {{"));
                        self.emit_sunk_block(block, depth + 2, &arg_vars);
                        self.line(depth + 1, "}");
                    }
                    self.line(depth + 1, "default: {");
                    self.emit_sunk_block(otherwise, depth + 2, &arg_vars);
                    self.line(depth + 1, "}");
                    self.line(depth, "}");
                    self.line(
                        depth,
                        &format!(
                            "let v{}: {ty_name} = {}({});",
                            id.0,
                            function_name(callee as usize),
                            arg_vars.join(", ")
                        ),
                    );
                    return;
                }
                // WGSL's switch: every selector a literal, no fallthrough.
                self.line(depth, &format!("var v{}: {ty_name};", id.0));
                self.line(depth, &format!("switch ({}) {{", v(scrutinee)));
                for (values, block) in arms {
                    let selectors = values
                        .iter()
                        .map(|value| format!("{value}i"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    self.line(depth + 1, &format!("case {selectors}: {{"));
                    let result = self.block(block, depth + 2);
                    self.line(depth + 2, &format!("v{} = {result};", id.0));
                    self.line(depth + 1, "}");
                }
                self.line(depth + 1, "default: {");
                let result = self.block(otherwise, depth + 2);
                self.line(depth + 2, &format!("v{} = {result};", id.0));
                self.line(depth + 1, "}");
                self.line(depth, "}");
                return;
            }
            Op::Loop {
                count,
                bound,
                init,
                until,
                body,
            } => {
                self.line(depth, &format!("var v{}: {ty_name} = {};", id.0, v(init)));
                let limit = match bound {
                    Some(bound) => format!("clamp({}, 0i, {count}i * i32({OPAQUE_ONE}))", v(bound)),
                    None if *count >= 2 => format!("({count}i * i32({OPAQUE_ONE}))"),
                    None => format!("{count}i"),
                };
                // The counter is `it<id>`, which never spells a WGSL type.
                let counts = self.module.accounted();
                // An accounted module keeps `it` after the loop: the
                // iterations whose body ran, which the following spend adds.
                if counts {
                    self.line(depth, &format!("var it{}: i32 = 0;", id.0));
                    self.line(
                        depth,
                        &format!("for (; it{0} < {limit}; it{0} = it{0} + 1) {{", id.0),
                    );
                } else {
                    self.line(
                        depth,
                        &format!(
                            "for (var it{0}: i32 = 0; it{0} < {limit}; it{0} = it{0} + 1) {{",
                            id.0
                        ),
                    );
                }
                self.loops.push((*id, true));
                let enclosing = self.group_look;
                if let Some(until) = until {
                    self.group_look = matches!(self.module.manifest.mode, Mode::Group { .. })
                        && meets(&body.body);
                    let done = self.block(until, depth + 1);
                    self.group_look = false;
                    self.line(depth + 1, &format!("if ({done}) {{ break; }}"));
                }
                let next = self.block(body, depth + 1);
                self.group_look = enclosing;
                self.line(depth + 1, &format!("v{} = {next};", id.0));
                self.loops.pop();
                self.line(depth, "}");
                return;
            }
            Op::Each { count, body } => {
                // The array a variable, each run of the body writing its
                // element at the counter's place.
                self.line(depth, &format!("var v{}: {ty_name};", id.0));
                let limit = if *count >= 2 {
                    format!("({count}i * i32({OPAQUE_ONE}))")
                } else {
                    format!("{count}i")
                };
                self.line(
                    depth,
                    &format!(
                        "for (var it{0}: i32 = 0; it{0} < {limit}; it{0} = it{0} + 1) {{",
                        id.0
                    ),
                );
                self.loops.push((*id, false));
                let element = self.block(body, depth + 1);
                if *count <= WRITTEN_PLACES {
                    // Each place written by name, so a driver may keep
                    // the array in registers: a computed place puts it in
                    // memory every thread reserves.
                    self.line(depth + 1, &format!("switch it{} {{", id.0));
                    for place in 0..*count {
                        let case = if place + 1 == *count {
                            "default".to_owned()
                        } else {
                            format!("case {place}i")
                        };
                        self.line(
                            depth + 2,
                            &format!("{case}: {{ v{}[{place}] = {element}; }}", id.0),
                        );
                    }
                    self.line(depth + 1, "}");
                } else {
                    self.line(depth + 1, &format!("v{0}[it{0}] = {element};", id.0));
                }
                self.loops.pop();
                self.line(depth, "}");
                return;
            }
            Op::Carried => match self.loops.iter().rev().find(|(_, carries)| *carries) {
                Some((id, _)) => format!("v{}", id.0),
                None => "carried".to_owned(),
            },
            Op::Index => match self.loops.last() {
                Some((id, _)) => format!("it{}", id.0),
                None => "i32(element)".to_owned(),
            },
            Op::Coord => match self.output_shape() {
                Shape::Volume => "coord".to_owned(),
                _ => "coord.xy".to_owned(),
            },
            Op::Domain => match self.output_shape() {
                Shape::Rows => "i32(bitcast<u32>(ctx[0].x))".to_owned(),
                Shape::Grid => "vec2<f32>(bitcast<vec2<u32>>(ctx[0].xy))".to_owned(),
                Shape::Volume => "vec3<f32>(vec2<f32>(bitcast<vec2<u32>>(ctx[0].xy)), f32(bitcast<u32>(ctx[1].z)))".to_owned(),
            },
            Op::Time => "ctx[0].z".to_owned(),
            Op::Clock => unreachable!("the GPU refuses a module holding a Double"),
            Op::Rate => "ctx[1].w".to_owned(),
            Op::Queued => "i32(bitcast<u32>(ctx[7].w))".to_owned(),
            Op::Pointer => "ctx[1].xy".to_owned(),
            Op::PointerDown => "button_down(0)".to_owned(),
            Op::Button(code) => format!("button_down({})", v(code)),
            Op::Wheel => "ctx[4].xy".to_owned(),
            Op::Pads => "i32(ctx[7].z)".to_owned(),
            Op::Stick(which) => format!("stick_at({})", v(which)),
            Op::Window => "ctx[4].zw".to_owned(),
            Op::Scale => "ctx[5].x".to_owned(),
            Op::Key(code) => format!("key_down({})", v(code)),
            Op::Typed(k) => format!("typed_at({})", v(k)),
            Op::Element => "i32(element)".to_owned(),
            Op::Count(input) => {
                let slot = CONTEXT_HEAD as u32 + input;
                format!("i32(bitcast<u32>(ctx[{slot}].x) * bitcast<u32>(ctx[{slot}].y) * bitcast<u32>(ctx[{slot}].z))")
            }
            Op::Size(input) => {
                let slot = CONTEXT_HEAD as u32 + input;
                match self.input_shape(*input) {
                    Shape::Rows => format!("i32(bitcast<u32>(ctx[{slot}].x))"),
                    Shape::Grid => format!("vec2<f32>(bitcast<vec2<u32>>(ctx[{slot}].xy))"),
                    Shape::Volume => format!("vec3<f32>(bitcast<vec3<u32>>(ctx[{slot}].xyz))"),
                }
            }
            Op::Sample(input) => {
                // The input has the output's shape: read this element.
                let own = match self.output_shape() {
                    Shape::Rows => "i32(element)",
                    Shape::Grid => "coord.xy",
                    Shape::Volume => "coord",
                };
                if self.textured.contains(&(*input as usize)) {
                    format!("at_in{input}({own})")
                } else {
                    format!("load_in{input}(index_in{input}({own}))")
                }
            }
            Op::At(input, index) => {
                if self.textured.contains(&(*input as usize)) {
                    format!("at_in{input}({})", v(index))
                } else if self.safety.in_bounds_rows_at.contains(id) {
                    format!("load_in{input}(u32({}))", v(index))
                } else {
                    format!("load_in{input}(index_in{input}({}))", v(index))
                }
            }
            Op::Part { input, at, path } => {
                // Only the part's words, at the path's offset, clamped
                // inside the element.
                let manifest = &self.module.manifest;
                let stride = manifest.inputs[*input as usize].ty.schema.value_words();
                let element = manifest.inputs[*input as usize].element();
                let layout = entelechy_ir::part_layout(&self.module.structs, element, path)
                    .expect("a path validation walked");
                let mut offset = format!("{}i", layout.base);
                for (index, count, part) in layout.steps {
                    let _ = write!(
                        offset,
                        " + clamp({}, 0i, {}i) * {part}i",
                        v(&index),
                        count as i64 - 1
                    );
                }
                let last = stride.saturating_sub(type_words(self.module, *ty));
                // The addressed element, else this one.
                let element_idx = match at {
                    Some(at) if self.safety.in_bounds_rows_at.contains(id) => {
                        format!("u32({})", v(at))
                    }
                    Some(at) => format!("index_in{input}({})", v(at)),
                    None => {
                        let own = match self.output_shape() {
                            Shape::Rows => "i32(element)",
                            Shape::Grid => "coord.xy",
                            Shape::Volume => "coord",
                        };
                        format!("index_in{input}({own})")
                    }
                };
                let base = format!("b{}", id.0);
                // In words, native `f16` scalars, or bytes for other narrow inputs.
                let encoding = input_encoding(self.module, *input as usize);
                let is_native_f16 = self.shader_f16
                    && encoding == Encoding::F16
                    && !self.textured.contains(&(*input as usize))
                    && !self
                        .packed
                        .iter()
                        .any(|group| group.contains(&(*input as usize)));
                if is_native_f16 {
                    self.line(
                        depth,
                        &format!(
                            "let {base} = {element_idx} * {stride}u + u32(clamp({offset}, 0i, {last}i));"
                        ),
                    );
                    let (expression, _) = compose(self.module, *ty, 0, &|_, k| {
                        format!("f32(in{input}[{base} + {k}u])")
                    });
                    expression
                } else {
                    let (element_size, scalar_size) = if encoding == Encoding::Word {
                        (stride, 1)
                    } else {
                        (
                            manifest.inputs[*input as usize].ty.schema.element_bytes(),
                            encoding.bytes(),
                        )
                    };
                    self.line(
                        depth,
                        &format!(
                            "let {base} = {element_idx} * {element_size}u + u32(clamp({offset}, 0i, {last}i)) * {scalar_size}u;"
                        ),
                    );
                    let (buffer, offset) =
                        input_source(self.module, self.packed, *input as usize, encoding);
                    let (expression, _) = load_expr(
                        self.module,
                        *ty,
                        &buffer,
                        &format!("({offset}{base})"),
                        0,
                        encoding,
                    );
                    expression
                }
            }
            Op::AtLinear(input, index) => format!("linear_in{input}({})", v(index)),
            Op::AtFiltered {
                input,
                at,
                repeat,
                lod,
                grad,
            } => {
                if let Some((ddx, ddy)) = grad {
                    let prefix = if *repeat { "grad_repeat" } else { "grad_clamp" };
                    format!("{prefix}_in{input}({}, {}, {})", v(at), v(ddx), v(ddy))
                } else if let Some(lod) = lod {
                    let prefix = if *repeat { "lod_repeat" } else { "lod_clamp" };
                    format!("{prefix}_in{input}({}, {})", v(at), v(lod))
                } else if *repeat {
                    format!("repeat_in{input}({})", v(at))
                } else {
                    format!("linear_in{input}({})", v(at))
                }
            }
        };
        let _ = self.function;
        self.line(depth, &format!("let v{}: {ty_name} = {expression};", id.0));
    }

    /// Returns the constant float lanes of `id` broadcast to `n` (`1..=4`) lanes,
    /// or `None` if `id` is not a compile-time float constant.
    fn const_lanes(&self, id: ValueId, n: usize) -> Option<[f32; 4]> {
        let &(lanes, count) = self.const_f32s.get(&id.0)?;
        if count == 1 {
            Some([lanes[0]; 4])
        } else if count as usize == n {
            Some(lanes)
        } else {
            None
        }
    }

    /// Emits exact binary exponentiation for a uniform positive integer exponent
    /// `1..=128`: identical on every IEEE 754 special value (`±0`, `±inf`, `NaN`,
    /// negative bases) with minimal multiplies and zero branches.
    fn emit_pow_int(
        &mut self,
        id: ValueId,
        depth: usize,
        ty: Type,
        base: String,
        k: u32,
    ) -> String {
        if k == 1 {
            return base;
        }
        if k == 2 {
            return format!("({base} * {base})");
        }
        if k == 3 {
            return format!("(({base} * {base}) * {base})");
        }
        let ty_name = wgsl_type(ty);
        let mut cur = base;
        let mut acc: Option<String> = None;
        let mut rem = k;
        let mut step = 0u32;
        while rem > 0 {
            if (rem & 1) != 0 {
                if rem == 1 {
                    return match acc {
                        None => cur,
                        Some(a) => format!("({a} * {cur})"),
                    };
                }
                acc = Some(match acc {
                    None => cur.clone(),
                    Some(a) => {
                        let tmp = format!("p{}_{step}", id.0);
                        step += 1;
                        self.line(depth, &format!("let {tmp}: {ty_name} = ({a} * {cur});"));
                        tmp
                    }
                });
            }
            rem >>= 1;
            if rem > 0 {
                let tmp = format!("p{}_{step}", id.0);
                step += 1;
                self.line(depth, &format!("let {tmp}: {ty_name} = ({cur} * {cur});"));
                cur = tmp;
            }
        }
        unreachable!("k >= 4 terminates at rem == 1")
    }

    fn float_fact(&self, id: ValueId) -> u8 {
        self.float_facts.get(&id.0).copied().unwrap_or(0)
    }

    /// Emits the tightest IEEE 754-2019 exact float `min` or `max` expression
    /// for two operands `a` and `b`, eliding NaN/signed-zero helpers whenever
    /// bit-level sound `float_facts` prove native WGSL `min`/`max` is identical.
    fn float_minmax_expr(
        &self,
        is_max: bool,
        ty: Type,
        suffix: &str,
        a: (ValueId, &str),
        b: (ValueId, &str),
    ) -> String {
        let n = usize::from(ty.components().unwrap_or(1));
        let (native_fn, zero_fn, const_fn, ref_fn) = if is_max {
            ("max", "max_zero", "max_const", "max_ref")
        } else {
            ("min", "min_zero", "min_const", "min_ref")
        };
        let fa = self.float_fact(a.0);
        let fb = self.float_fact(b.0);
        let classify = |id: ValueId| -> Option<bool> {
            let lanes = self.const_lanes(id, n)?;
            if lanes[..n].iter().all(|f| f.to_bits() == 0) {
                Some(true) // exact +0.0 on every lane
            } else if lanes[..n].iter().all(|f| !f.is_nan() && *f != 0.0) {
                Some(false) // non-NaN, non-zero on every lane
            } else {
                None
            }
        };
        if let Some(is_pos_zero) = classify(b.0) {
            return if is_pos_zero {
                if (fa & FF_NON_NEG) != 0 {
                    if is_max {
                        a.1.to_owned()
                    } else {
                        b.1.to_owned()
                    }
                } else {
                    format!("{zero_fn}{suffix}({})", a.1)
                }
            } else if (fa & FF_NON_NAN) != 0 {
                format!("{native_fn}({}, {})", a.1, b.1)
            } else {
                format!("{const_fn}{suffix}({}, {})", a.1, b.1)
            };
        }
        if let Some(is_pos_zero) = classify(a.0) {
            return if is_pos_zero {
                if (fb & FF_NON_NEG) != 0 {
                    if is_max {
                        b.1.to_owned()
                    } else {
                        a.1.to_owned()
                    }
                } else {
                    format!("{zero_fn}{suffix}({})", b.1)
                }
            } else if (fb & FF_NON_NAN) != 0 {
                format!("{native_fn}({}, {})", b.1, a.1)
            } else {
                format!("{const_fn}{suffix}({}, {})", b.1, a.1)
            };
        }
        if (fa & fb & FF_NON_NAN) != 0 && ((fa | fb) & FF_POS) != 0 {
            return format!("{native_fn}({}, {})", a.1, b.1);
        }
        format!("{ref_fn}{suffix}({}, {})", a.1, b.1)
    }

    fn intrinsic(
        &mut self,
        id: ValueId,
        depth: usize,
        intrinsic: Intrinsic,
        args: &[ValueId],
        ty: Type,
    ) -> String {
        let v = |id: &ValueId| format!("v{}", id.0);
        if intrinsic == Intrinsic::StopGrad {
            return v(&args[0]);
        }
        let list = args.iter().map(v).collect::<Vec<_>>().join(", ");
        let splat = |id: &ValueId, target: Type| {
            if target.lanes().is_some()
                && matches!(self.type_of(*id), Type::Float | Type::Int | Type::Long)
            {
                format!("{}({})", wgsl_type(target), v(id))
            } else {
                v(id)
            }
        };
        let from = self.type_of(args[0]).scalar();
        let lanes = ty.lanes().map(|(n, _)| n);
        let suffix = |base: &str| match lanes {
            Some(n) => format!("{base}{n}"),
            None => base.to_owned(),
        };
        let long_args = args.iter().any(|arg| self.type_of(*arg) == Type::Long);
        if self.pairs && (ty == Type::Long || long_args) {
            let a = |k: usize| v(&args[k]);
            return match intrinsic {
                Intrinsic::ToFloat => format!("long_to_f32({})", a(0)),
                Intrinsic::ToInt => format!("bitcast<i32>({}.x)", a(0)),
                Intrinsic::ToLong => match self.type_of(args[0]) {
                    Type::Long => a(0),
                    Type::Float => format!("to_long({})", a(0)),
                    Type::Bool => format!("long_from_bool({})", a(0)),
                    _ => format!("long_from_int({})", a(0)),
                },
                Intrinsic::Sign => format!("sign_i64({})", a(0)),
                Intrinsic::Abs => format!("abs_i64({})", a(0)),
                Intrinsic::Min => format!("min_i64({}, {})", a(0), a(1)),
                Intrinsic::Max => format!("max_i64({}, {})", a(0), a(1)),
                Intrinsic::Clamp => format!("clamp_i64({}, {}, {})", a(0), a(1), a(2)),
                Intrinsic::AddWrap => format!("add_wrap_i64({}, {})", a(0), a(1)),
                Intrinsic::SubWrap => format!("sub_wrap_i64({}, {})", a(0), a(1)),
                Intrinsic::MulWrap => format!("mul_wrap_i64({}, {})", a(0), a(1)),
                other => unreachable!("pairs_take refuses `{}` on a Long", other.name()),
            };
        }
        match intrinsic {
            Intrinsic::ToFloat => format!("{}({list})", wgsl_type(ty)),
            // A long keeps its low 32 bits.
            Intrinsic::ToInt if from == Some(Type::Long) => format!("{}({list})", wgsl_type(ty)),
            // Saturating from a float; WGSL's conversion otherwise.
            Intrinsic::ToLong if from == Some(Type::Float) => {
                format!("{}({list})", suffix("to_long"))
            }
            Intrinsic::ToLong => format!("{}({list})", wgsl_type(ty)),
            Intrinsic::Sign if from == Some(Type::Long) => match lanes {
                Some(n) => format!("sign_i64x{n}({list})"),
                None => format!("sign_i64({list})"),
            },
            // Saturating (`to_int` in the preamble); a Bool or float proved
            // inside `[-2^31, 2^31 - 128]` converts directly via `i32(...)`.
            Intrinsic::ToInt => match (self.type_of(args[0]), ty) {
                (Type::Bool, _) => format!("{}({list})", wgsl_type(ty)),
                _ if (self.float_fact(args[0]) & FF_IN_I32) != 0 => {
                    format!("{}({list})", wgsl_type(ty))
                }
                (_, Type::IVec2) => format!("to_int2({list})"),
                (_, Type::IVec3) => format!("to_int3({list})"),
                (_, Type::IVec4) => format!("to_int4({list})"),
                _ => format!("to_int({list})"),
            },
            // Positive integer constant exponents (`1..=128`) expand directly to
            // minimal binary-exponentiation multiplies; finite positive non-integer
            // constant exponents use direct `pow` when the base is proved strictly
            // positive & finite, else branchless `pow_pos_const`; general exponents
            // fall back to `pow_ref`. All paths match IEEE 754 on `±0`, `±inf`,
            // `NaN`, and negative bases.
            Intrinsic::Pow => {
                let base = splat(&args[0], ty);
                let n = usize::from(ty.components().unwrap_or(1));
                if let Some(lanes) = self.const_lanes(args[1], n) {
                    let first = lanes[0];
                    let uniform = lanes[..n].iter().all(|f| f.to_bits() == first.to_bits());
                    if uniform
                        && first.is_finite()
                        && (1.0..=128.0).contains(&first)
                        && first.fract() == 0.0
                    {
                        return self.emit_pow_int(id, depth, ty, base, first as u32);
                    }
                    if lanes[..n]
                        .iter()
                        .all(|f| f.is_finite() && *f > 0.0 && f.fract() != 0.0)
                    {
                        let fb = self.float_fact(args[0]);
                        if (fb & (FF_POS | FF_FINITE)) == (FF_POS | FF_FINITE) {
                            return format!("pow({base}, {})", splat(&args[1], ty));
                        }
                        return format!(
                            "{}({}, {})",
                            suffix("pow_pos_const"),
                            base,
                            splat(&args[1], ty)
                        );
                    }
                }
                format!("{}({}, {})", suffix("pow_ref"), base, splat(&args[1], ty))
            }
            // A device's `tanh` may give NaN far out (Metal's from 45 on);
            // a Float's tanh is exactly ±1 past ±9.01, so the argument is
            // held to ±15 and every answer is the reference's.
            Intrinsic::Tanh => {
                let t = wgsl_type(ty);
                format!("tanh(clamp({list}, {t}(-15.0), {t}(15.0)))")
            }
            // `atan2_ref` defines the angle at the origin.
            Intrinsic::Atan2 => format!("atan2_ref({}, {})", v(&args[0]), v(&args[1])),
            // Float `min`, `max`, `clamp` follow IEEE 754-2019 maximumNumber /
            // minimumNumber; constant bounds select compact exact fast paths.
            Intrinsic::Min | Intrinsic::Max | Intrinsic::Clamp if float_lanes(ty) => {
                let suffix = match ty {
                    Type::Vec2 => "2",
                    Type::Vec3 => "3",
                    Type::Vec4 => "4",
                    _ => "",
                };
                let n = usize::from(ty.components().unwrap_or(1));
                let a: Vec<String> = args.iter().map(|arg| splat(arg, ty)).collect();
                match intrinsic {
                    Intrinsic::Min => self.float_minmax_expr(
                        false,
                        ty,
                        suffix,
                        (args[0], &a[0]),
                        (args[1], &a[1]),
                    ),
                    Intrinsic::Max => {
                        self.float_minmax_expr(true, ty, suffix, (args[0], &a[0]), (args[1], &a[1]))
                    }
                    _ => {
                        let fx = self.float_fact(args[0]);
                        if let (Some(lo), Some(hi)) =
                            (self.const_lanes(args[1], n), self.const_lanes(args[2], n))
                        {
                            if (0..n).all(|k| lo[k].to_bits() == 0 && hi[k] == 1.0) {
                                let one = if n == 1 {
                                    "1.0".to_owned()
                                } else {
                                    format!("{}(1.0)", wgsl_type(ty))
                                };
                                if (fx & FF_NON_NEG) != 0 {
                                    return format!("min({}, {one})", a[0]);
                                }
                                if (fx & FF_NON_NAN) != 0 {
                                    let zero = if n == 1 {
                                        "0.0".to_owned()
                                    } else {
                                        format!("{}(0.0)", wgsl_type(ty))
                                    };
                                    return format!(
                                        "select(min({}, {one}), {zero}, {} <= {zero})",
                                        a[0], a[0]
                                    );
                                }
                                return format!("saturate_ref{suffix}({})", a[0]);
                            }
                            if (0..n).all(|k| {
                                !lo[k].is_nan()
                                    && !hi[k].is_nan()
                                    && lo[k] < hi[k]
                                    && lo[k].to_bits() != (-0.0f32).to_bits()
                                    && hi[k] != 0.0
                            }) {
                                if (fx & FF_NON_NAN) != 0
                                    && (0..n).all(|k| lo[k] != 0.0 || (fx & FF_NON_NEG) != 0)
                                {
                                    return format!("clamp({}, {}, {})", a[0], a[1], a[2]);
                                }
                                return format!(
                                    "clamp_const{suffix}({}, {}, {})",
                                    a[0], a[1], a[2]
                                );
                            }
                        }
                        let lower = self.float_minmax_expr(
                            true,
                            ty,
                            suffix,
                            (args[0], &a[0]),
                            (args[1], &a[1]),
                        );
                        if let Some(hi) = self.const_lanes(args[2], n) {
                            if hi[..n].iter().all(|f| f.to_bits() == 0) {
                                return format!("min_zero{suffix}({lower})");
                            }
                            if hi[..n].iter().all(|f| !f.is_nan() && *f != 0.0) {
                                if (fx & FF_NON_NAN) != 0
                                    || self
                                        .const_lanes(args[1], n)
                                        .is_some_and(|lo| lo[..n].iter().all(|f| !f.is_nan()))
                                {
                                    return format!("min({lower}, {})", a[2]);
                                }
                                return format!("min_const{suffix}({lower}, {})", a[2]);
                            }
                        }
                        format!("min_ref{suffix}({lower}, {})", a[2])
                    }
                }
            }
            // Every operand at the result's type; a Float broadcasts.
            Intrinsic::Min | Intrinsic::Max | Intrinsic::Clamp | Intrinsic::Mix => format!(
                "{}({})",
                intrinsic.name(),
                args.iter()
                    .map(|arg| splat(arg, ty))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            // WGSL's integer arithmetic wraps.
            Intrinsic::AddWrap => format!("({} + {})", v(&args[0]), v(&args[1])),
            Intrinsic::SubWrap => format!("({} - {})", v(&args[0]), v(&args[1])),
            Intrinsic::MulWrap => format!("({} * {})", v(&args[0]), v(&args[1])),
            Intrinsic::Popcount => format!("countOneBits({list})"),
            Intrinsic::Clz => format!("countLeadingZeros({list})"),
            Intrinsic::Bits => format!("bitcast<i32>({list})"),
            Intrinsic::FromBits => format!("bitcast<f32>({list})"),
            Intrinsic::StopGrad => v(&args[0]),
            Intrinsic::Ctz => format!("countTrailingZeros({list})"),
            Intrinsic::Rotl => format!("rotl_i32({list})"),
            Intrinsic::Rotr => format!("rotr_i32({list})"),
            Intrinsic::Ult => format!("(u32({}) < u32({}))", v(&args[0]), v(&args[1])),
            Intrinsic::Udiv => {
                let helper = if self.const_nonzero_int.contains(&args[1].0) {
                    "udiv_u32"
                } else {
                    "udiv_checked"
                };
                format!("i32({helper}(u32({}), u32({})))", v(&args[0]), v(&args[1]))
            }
            Intrinsic::Urem => {
                let helper = if self.const_nonzero_int.contains(&args[1].0) {
                    "urem_u32"
                } else {
                    "urem_checked"
                };
                format!("i32({helper}(u32({}), u32({})))", v(&args[0]), v(&args[1]))
            }
            Intrinsic::Mulhi => format!("mulhi_i32({list})"),
            Intrinsic::Umulhi => format!(
                "i32(umulhi_u32(u32({}), u32({})))",
                v(&args[0]),
                v(&args[1])
            ),
            Intrinsic::Step => {
                let n = usize::from(ty.components().unwrap_or(1));
                let edge_non_nan = self
                    .const_lanes(args[0], n)
                    .is_some_and(|lanes| lanes[..n].iter().all(|f| !f.is_nan()));
                if edge_non_nan && (self.float_fact(args[1]) & FF_NON_NAN) != 0 {
                    let (f0, f1) = if n == 1 {
                        ("0.0".to_owned(), "1.0".to_owned())
                    } else {
                        let ft = wgsl_type(ty);
                        (format!("{ft}(0.0)"), format!("{ft}(1.0)"))
                    };
                    return format!(
                        "select({f0}, {f1}, {} >= {})",
                        splat(&args[1], ty),
                        splat(&args[0], ty)
                    );
                }
                let helper = if edge_non_nan {
                    "step_const"
                } else {
                    "step_ref"
                };
                format!(
                    "{}({}, {})",
                    suffix(helper),
                    splat(&args[0], ty),
                    splat(&args[1], ty)
                )
            }
            // The interpreter's rule, defined where `low >= high`; constant
            // distinct edges skip the zero-width guard (and use native
            // `saturate` / exact power-of-2 reciprocal multiply when sound).
            Intrinsic::Smoothstep => {
                let n = usize::from(ty.components().unwrap_or(1));
                let sfx = match ty {
                    Type::Vec2 => "2",
                    Type::Vec3 => "3",
                    Type::Vec4 => "4",
                    _ => "",
                };
                let l_expr = splat(&args[0], ty);
                let x_expr = v(&args[2]);
                if let (Some(lo), Some(hi)) =
                    (self.const_lanes(args[0], n), self.const_lanes(args[1], n))
                    && (0..n).all(|k| {
                        let d = hi[k] - lo[k];
                        lo[k].is_finite() && hi[k].is_finite() && d.is_finite() && d != 0.0
                    })
                {
                    let non_nan_x = (self.float_fact(args[2]) & FF_NON_NAN) != 0;
                    let ds: [f32; 4] = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], hi[3] - lo[3]];
                    let exact_pow2 = (0..n).all(|k| {
                        let d = ds[k];
                        let a = d.abs();
                        d.is_normal()
                            && (d.to_bits() & 0x007F_FFFF) == 0
                            && (1.0 / 65536.0..=65536.0).contains(&a)
                    });
                    let fmt_vec = |vals: &[f32]| -> String {
                        if n == 1 {
                            literal(&Value::Float(vals[0]))
                        } else {
                            let parts = vals
                                .iter()
                                .map(|&f| literal(&Value::Float(f)))
                                .collect::<Vec<_>>()
                                .join(", ");
                            format!("{}({parts})", wgsl_type(ty))
                        }
                    };
                    if exact_pow2 {
                        let invs: Vec<f32> = ds[..n].iter().map(|&d| 1.0 / d).collect();
                        let helper = if non_nan_x {
                            "smoothstep_fast_mul"
                        } else {
                            "smoothstep_const_mul"
                        };
                        return format!("{helper}{sfx}({l_expr}, {}, {x_expr})", fmt_vec(&invs));
                    }
                    let helper = if non_nan_x {
                        "smoothstep_fast"
                    } else {
                        "smoothstep_const"
                    };
                    return format!("{helper}{sfx}({l_expr}, {}, {x_expr})", fmt_vec(&ds[..n]));
                }
                format!(
                    "smoothstep_ref{sfx}({l_expr}, {}, {x_expr})",
                    splat(&args[1], ty)
                )
            }
            other => format!("{}({list})", other.name()),
        }
    }

    /// The shape the entry maps over: the output's for a map, else the
    /// first input's.
    fn output_shape(&self) -> Shape {
        let manifest = &self.module.manifest;
        match manifest.mode {
            Mode::Reduce | Mode::Scan | Mode::Scatter { .. } | Mode::Prefix { .. } => {
                manifest.inputs.first().map_or(Shape::Rows, |p| p.shape())
            }
            Mode::Map | Mode::Group { .. } => {
                manifest.outputs.first().map_or(Shape::Grid, |p| p.shape())
            }
        }
    }

    fn input_shape(&self, input: u32) -> Shape {
        self.module.manifest.inputs[input as usize].shape()
    }

    fn type_of(&self, id: ValueId) -> Type {
        self.types.get(&id.0).copied().unwrap_or(Type::Float)
    }
}

/// Whether `ty` is a Float or float vector, where the float rule of
/// `min`, `max` and `clamp` applies.
pub(crate) fn float_lanes(ty: Type) -> bool {
    matches!(ty, Type::Float | Type::Vec2 | Type::Vec3 | Type::Vec4)
}

pub(crate) struct FlatIfStep<'a> {
    pub(crate) prelude: &'a [Instruction],
    pub(crate) condition: ValueId,
    pub(crate) invert: bool,
    pub(crate) arm: &'a Block,
}

const MIN_FLAT_IF_CHAIN: usize = 8;

fn tail_if(block: &Block) -> Option<(&[Instruction], ValueId, &Block, &Block)> {
    let (last, prefix) = block.body.split_last()?;
    if block.result != last.id {
        return None;
    }
    match &last.op {
        Op::If {
            condition,
            then,
            otherwise,
        } if !(speculable(then) && speculable(otherwise) && selectable(last.ty)) => {
            Some((prefix, *condition, then, otherwise))
        }
        _ => None,
    }
}

/// Unrolls a linear chain of nested `Op::If` blocks into flat dispatch steps so
/// emitted WGSL/GLSL stays at constant nesting depth 2 (`loop { if (...) { ...; break; } }`),
/// avoiding browser WGSL compiler nesting/chaining limits (e.g. Tint's 127-statement cap).
pub(crate) fn collect_if_chain<'a>(
    condition: ValueId,
    then: &'a Block,
    otherwise: &'a Block,
) -> Option<(Vec<FlatIfStep<'a>>, &'a Block)> {
    let mut steps = Vec::new();
    let mut cur_prelude: &'a [Instruction] = &[];
    let mut cur_cond = condition;
    let mut cur_then = then;
    let mut cur_else = otherwise;
    loop {
        if let Some((prefix, next_cond, next_then, next_else)) = tail_if(cur_else) {
            steps.push(FlatIfStep {
                prelude: cur_prelude,
                condition: cur_cond,
                invert: false,
                arm: cur_then,
            });
            cur_prelude = prefix;
            cur_cond = next_cond;
            cur_then = next_then;
            cur_else = next_else;
        } else if let Some((prefix, next_cond, next_then, next_else)) = tail_if(cur_then) {
            steps.push(FlatIfStep {
                prelude: cur_prelude,
                condition: cur_cond,
                invert: true,
                arm: cur_else,
            });
            cur_prelude = prefix;
            cur_cond = next_cond;
            cur_then = next_then;
            cur_else = next_else;
        } else {
            steps.push(FlatIfStep {
                prelude: cur_prelude,
                condition: cur_cond,
                invert: false,
                arm: cur_then,
            });
            break;
        }
    }
    if steps.len() >= MIN_FLAT_IF_CHAIN {
        Some((steps, cur_else))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::super::map;

    #[test]
    fn safety_facts_elide_proved_wgsl_bounds_and_div_checks() {
        let proved = entelechy_compiler::compile(
            r#"
            kernel test.proved_elision@1 {
                requires { field.read; field.write; }
                input buf: Rows<Int>;
                output out: Rows<Int>;
                compute {
                    let n = count(buf);
                    let arr = [10, 20, 30, 40];
                    var acc = 0;
                    if n >= 2 {
                        loop n - 1 {
                            let i = index();
                            acc += at(buf, i + 1);
                        }
                    }
                    loop 4 {
                        let j = index();
                        acc += arr[j] + 100 / (j + 1);
                    }
                    return acc;
                }
            }
            "#,
        )
        .expect("proved kernel compiles");
        let wgsl = map::emit(&proved);
        let entry_fn = wgsl
            .split("fn entry(")
            .nth(1)
            .and_then(|rest| rest.split("fn main(").next())
            .expect("shader has entry");
        assert!(
            entry_fn.contains("load_in0(u32(") && !entry_fn.contains("index_in0("),
            "proved `at(buf, i + 1)` should elide `index_in0` clamp:\n{entry_fn}"
        );
        assert!(
            !entry_fn.contains("[clamp("),
            "proved `arr[j]` should elide subscript `clamp`:\n{entry_fn}"
        );
        assert!(
            !entry_fn.contains("div_i32("),
            "proved `100 / (j + 1)` should elide `div_i32`:\n{entry_fn}"
        );

        let unproved = entelechy_compiler::compile(
            r#"
            kernel test.unproved_elision@1 {
                requires { field.read; field.write; }
                input buf: Rows<Int>;
                param k: Int = 0;
                output out: Rows<Int>;
                compute {
                    let arr = [10, 20, 30, 40];
                    return at(buf, k) + arr[k] + 100 / k;
                }
            }
            "#,
        )
        .expect("unproved kernel compiles");
        let unproved_wgsl = map::emit(&unproved);
        let unproved_entry = unproved_wgsl
            .split("fn entry(")
            .nth(1)
            .and_then(|rest| rest.split("fn main(").next())
            .expect("shader has entry");
        assert!(
            unproved_entry.contains("index_in0("),
            "unproved `at(buf, k)` must retain `index_in0` clamp:\n{unproved_entry}"
        );
        assert!(
            unproved_entry.contains("[clamp("),
            "unproved `arr[k]` must retain subscript `clamp`:\n{unproved_entry}"
        );
        assert!(
            unproved_entry.contains("div_i32("),
            "unproved `100 / k` must retain `div_i32`:\n{unproved_entry}"
        );
    }
}
