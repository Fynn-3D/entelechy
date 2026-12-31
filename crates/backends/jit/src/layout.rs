//! How a value of an IR type lies in memory for native and WebAssembly
//! code: its scalars in layout order, one lane each. A 32-bit scalar is
//! one word; a `Double` or `Long` is two words, low first
//! (little-endian on every JIT target).

use entelechy_abi::Type;
use entelechy_ir::Module;

/// One scalar of a value, by what holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    F32,
    F64,
    I32,
    I64,
}

impl Lane {
    /// Bytes it takes in memory.
    pub(crate) fn bytes(self) -> u32 {
        match self {
            Lane::F32 | Lane::I32 => 4,
            Lane::F64 | Lane::I64 => 8,
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn is_float(self) -> bool {
        matches!(self, Lane::F32 | Lane::F64)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn is_wide(self) -> bool {
        matches!(self, Lane::I64 | Lane::F64)
    }
}

/// The lanes of a value of `ty`, in layout order.
pub(crate) fn lanes(module: &Module, ty: Type) -> Vec<Lane> {
    match ty {
        Type::Struct(index) => module.structs[index as usize]
            .fields
            .iter()
            .flat_map(|field| lanes(module, field.ty))
            .collect(),
        other => {
            let (scalar, n) = other.shape().unwrap_or((Type::Float, 1));
            let lane = match scalar {
                Type::Float => Lane::F32,
                Type::Double => Lane::F64,
                Type::Long => Lane::I64,
                _ => Lane::I32,
            };
            vec![lane; usize::from(n)]
        }
    }
}

/// A scalar's width in memory.
pub(crate) trait Width: Copy {
    /// Bytes it takes.
    fn width(self) -> u32;
}

impl Width for Lane {
    fn width(self) -> u32 {
        self.bytes()
    }
}

/// Where each of `words` begins in memory, in bytes.
pub(crate) fn byte_offsets<W: Width>(words: &[W]) -> Vec<u32> {
    let mut at = 0;
    words
        .iter()
        .map(|word| {
            let here = at;
            at += word.width();
            here
        })
        .collect()
}

/// Bytes `words` take in memory.
pub(crate) fn byte_size<W: Width>(words: &[W]) -> u32 {
    words.iter().map(|word| word.width()).sum()
}

/// Whether a value of `ty` holds a 64-bit scalar anywhere.
pub(crate) fn holds_wide(module: &Module, ty: Type) -> bool {
    lanes(module, ty).iter().any(|lane| lane.bytes() == 8)
}

/// The lane at which field `field` of struct `index` begins.
pub(crate) fn field_offset(module: &Module, index: u32, field: usize) -> usize {
    module.structs[index as usize].fields[..field]
        .iter()
        .map(|f| lanes(module, f.ty).len())
        .sum()
}

/// Flattened read-only lookup table derived from a pure-constant dense
/// `Op::Match`, with `otherwise` stored in every gap slot and at the trailing
/// sentinel index `span`.
#[cfg(all(not(target_arch = "wasm32"), feature = "native"))]
pub(crate) struct ConstMatchTable {
    pub(crate) lo: i32,
    pub(crate) span: usize,
    pub(crate) nwords: usize,
    pub(crate) words: Vec<u32>,
}

/// Evaluates a pure-constant dense `Op::Match` into a branchless read-only
/// lookup table when every arm and `otherwise` yield compile-time 32-bit
/// constants (1..=4 words) over a compact scrutinee range (`3..=512` slots).
#[cfg(all(not(target_arch = "wasm32"), feature = "native"))]
pub(crate) fn const_match_table(
    module: &Module,
    ty: Type,
    arms: &[(Vec<i32>, entelechy_ir::Block)],
    otherwise: &entelechy_ir::Block,
    outer_constants: &std::collections::HashMap<u32, Vec<u32>>,
    outer_types: &[Type],
) -> Option<ConstMatchTable> {
    use entelechy_ir::{Op, UnaryOp, ValueId};
    use std::collections::HashMap;

    let lane_list = lanes(module, ty);
    let nwords = lane_list.len();
    if nwords == 0 || nwords > 4 || lane_list.iter().any(|l| l.bytes() != 4) {
        return None;
    }

    let eval_block = |block: &entelechy_ir::Block| -> Option<Vec<u32>> {
        let mut local_consts: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut local_types: HashMap<u32, Type> = HashMap::new();
        fn lookup<'a>(
            id: ValueId,
            locals: &'a HashMap<u32, Vec<u32>>,
            outer: &'a HashMap<u32, Vec<u32>>,
        ) -> Option<&'a [u32]> {
            locals
                .get(&id.0)
                .or_else(|| outer.get(&id.0))
                .map(Vec::as_slice)
        }
        let lookup_ty = |id: ValueId, locals: &HashMap<u32, Type>| -> Option<Type> {
            locals
                .get(&id.0)
                .copied()
                .or_else(|| outer_types.get(id.0 as usize).copied())
        };
        for inst in &block.body {
            if holds_wide(module, inst.ty) {
                return None;
            }
            let words = match &inst.op {
                Op::Const(value) => value.words(),
                Op::Construct(parts) => {
                    let float_vec = inst.ty.components().is_some();
                    let mut out = Vec::new();
                    for part in parts {
                        let pw = lookup(*part, &local_consts, outer_constants)?;
                        if float_vec {
                            let pt = lookup_ty(*part, &local_types)?;
                            match pt {
                                Type::Float => out.extend_from_slice(pw),
                                Type::Int | Type::Bool => {
                                    let iv = pw.first().copied()? as i32;
                                    out.push((iv as f32).to_bits());
                                }
                                _ => return None,
                            }
                        } else {
                            out.extend_from_slice(pw);
                        }
                    }
                    out
                }
                Op::Extract(source, component) => {
                    let sw = lookup(*source, &local_consts, outer_constants)?;
                    let st = lookup_ty(*source, &local_types)?;
                    let (start, n) = match st {
                        Type::Struct(index) => (
                            field_offset(module, index, *component as usize),
                            lanes(module, inst.ty).len(),
                        ),
                        other if other.order().is_some() => {
                            let n = usize::from(other.order().unwrap_or(1));
                            (*component as usize * n, n)
                        }
                        _ => (*component as usize, 1),
                    };
                    sw.get(start..start + n)?.to_vec()
                }
                Op::Unary(UnaryOp::Neg, a) => {
                    let aw = lookup(*a, &local_consts, outer_constants)?;
                    let at = lookup_ty(*a, &local_types)?;
                    if at.is_int_kind() {
                        let mut out = Vec::with_capacity(aw.len());
                        for &w in aw {
                            let v = w as i32;
                            out.push(v.checked_neg()? as u32);
                        }
                        out
                    } else if at.is_float_kind() {
                        aw.iter().map(|&w| (-f32::from_bits(w)).to_bits()).collect()
                    } else {
                        return None;
                    }
                }
                _ => return None,
            };
            local_types.insert(inst.id.0, inst.ty);
            local_consts.insert(inst.id.0, words);
        }
        let res = lookup(block.result, &local_consts, outer_constants)?;
        (res.len() == nwords).then(|| res.to_vec())
    };

    let all: Vec<(i32, usize)> = arms
        .iter()
        .enumerate()
        .flat_map(|(index, (values, _))| values.iter().map(move |v| (*v, index)))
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
    if !(3..=512).contains(&span_i64) {
        return None;
    }
    let span = span_i64 as usize;
    if span > all.len() * 4 + 16 {
        return None;
    }

    let default_words = eval_block(otherwise)?;
    let mut arm_words = Vec::with_capacity(arms.len());
    for (_, arm) in arms {
        arm_words.push(eval_block(arm)?);
    }

    let mut words = Vec::with_capacity((span + 1) * nwords);
    for _ in 0..=span {
        words.extend_from_slice(&default_words);
    }
    for (v, arm_idx) in &all {
        let slot = (*v as i64 - lo as i64) as usize;
        let base = slot * nwords;
        words[base..base + nwords].copy_from_slice(&arm_words[*arm_idx]);
    }
    Some(ConstMatchTable {
        lo,
        span,
        nwords,
        words,
    })
}
