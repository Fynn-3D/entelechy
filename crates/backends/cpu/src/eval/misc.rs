//! Out-of-line cold execution for [`MiscOp`]: 64-bit operations, generic
//! multi-word arithmetic, filtered/linear texture sampling, host inputs, and
//! group `Lanes` execution. Kept `#[cold] #[inline(never)]` so the hot
//! 16-byte dispatch loop stays compact in L1i and register-light.

use entelechy_ir::BinaryOp;

use crate::{ArithmeticError, ExecutionError};

use super::code::*;
use super::run::{
    Held, Machine, address_index, d, f, l, own_index, place, put_wide, read_address, write_extent,
};

impl<'p, 's> Machine<'p, 's> {
    /// Executes `code.misc[idx]`. Returns `Some(next_pc)` when the op redirects
    /// control flow (large loops or `Lanes`), or `None` to advance normally.
    #[cold]
    #[inline(never)]
    pub(super) fn step_misc<const TRACE: bool>(
        &mut self,
        code: &Code,
        idx: usize,
        fp: usize,
    ) -> Result<Option<usize>, ExecutionError> {
        let program = self.program;
        let op = &code.misc[idx];
        let s = &mut self.stack;
        match op {
            MiscOp::ConstWords { dst, off, n } => {
                s[fp + dst..fp + dst + n].copy_from_slice(&code.words_pool[*off..*off + *n]);
            }
            MiscOp::Param { dst, at, n } => {
                s[fp + dst..fp + dst + n].copy_from_slice(&program.params[*at..*at + *n]);
            }
            MiscOp::Move { dst, src, n } => {
                if src != dst {
                    s.copy_within(fp + src..fp + src + n, fp + dst);
                }
            }
            MiscOp::Gather { dst, parts } => {
                let mut cursor = fp + dst;
                for part in parts {
                    s.copy_within(fp + part.at..fp + part.at + part.n, cursor);
                    cursor += part.n;
                }
            }
            MiscOp::Vector { dst, parts } => {
                for (k, (src, widen)) in parts.iter().enumerate() {
                    let word = s[fp + src];
                    s[fp + dst + k] = match widen {
                        Widen::Float => word,
                        Widen::Int => (word as i32 as f32).to_bits(),
                    };
                }
            }
            MiscOp::Subscript {
                dst,
                base,
                index,
                count,
                n,
            } => {
                let k = (s[fp + index] as i32).clamp(0, *count as i32 - 1) as usize;
                s.copy_within(fp + base + k * n..fp + base + (k + 1) * n, fp + dst);
            }
            MiscOp::DMap1 {
                f: fop,
                dst,
                src,
                n,
            } => {
                for i in 0..*n {
                    let v = fop(d(s, fp + src + 2 * i));
                    put_wide(s, fp + dst + 2 * i, v.to_bits());
                }
            }
            MiscOp::DMap2 {
                f: fop,
                dst,
                a,
                sa,
                b,
                sb,
                n,
            } => {
                for i in 0..*n {
                    let v = fop(d(s, fp + a + 2 * i * sa), d(s, fp + b + 2 * i * sb));
                    put_wide(s, fp + dst + 2 * i, v.to_bits());
                }
            }
            MiscOp::DMap3 {
                f: fop,
                dst,
                a,
                sa,
                b,
                sb,
                c,
                sc,
                n,
            } => {
                for i in 0..*n {
                    let v = fop(
                        d(s, fp + a + 2 * i * sa),
                        d(s, fp + b + 2 * i * sb),
                        d(s, fp + c + 2 * i * sc),
                    );
                    put_wide(s, fp + dst + 2 * i, v.to_bits());
                }
            }
            MiscOp::DCmp { op, dst, a, b } => {
                let (a, b) = (d(s, fp + a), d(s, fp + b));
                let holds = match op {
                    BinaryOp::Less => a < b,
                    BinaryOp::LessEqual => a <= b,
                    BinaryOp::Greater => a > b,
                    _ => a >= b,
                };
                s[fp + dst] = holds as u32;
            }
            MiscOp::DEq {
                dst,
                a,
                b,
                n,
                negate,
            } => {
                let equal = (0..*n).all(|i| d(s, fp + a + 2 * i) == d(s, fp + b + 2 * i));
                s[fp + dst] = (equal != *negate) as u32;
            }
            MiscOp::LBin {
                op,
                dst,
                a,
                sa,
                b,
                sb,
                n,
            } => {
                for i in 0..*n {
                    let (a, b) = (
                        l(&self.stack, fp + a + 2 * i * sa),
                        l(&self.stack, fp + b + 2 * i * sb),
                    );
                    let result = match op {
                        BinaryOp::Add => a.checked_add(b).ok_or(ArithmeticError::Overflow),
                        BinaryOp::Sub => a.checked_sub(b).ok_or(ArithmeticError::Overflow),
                        BinaryOp::Mul => a.checked_mul(b).ok_or(ArithmeticError::Overflow),
                        BinaryOp::Div if b == 0 => Err(ArithmeticError::DivisionByZero),
                        BinaryOp::Div => a.checked_div(b).ok_or(ArithmeticError::Overflow),
                        BinaryOp::Rem if b == 0 => Err(ArithmeticError::DivisionByZero),
                        BinaryOp::Rem => a.checked_rem(b).ok_or(ArithmeticError::Overflow),
                        BinaryOp::BitAnd => Ok(a & b),
                        BinaryOp::BitOr => Ok(a | b),
                        BinaryOp::BitXor => Ok(a ^ b),
                        BinaryOp::Shl => Ok(a.wrapping_shl(b as u32)),
                        BinaryOp::Shr => Ok(a.wrapping_shr(b as u32)),
                        BinaryOp::Ushr => Ok((a as u64).wrapping_shr(b as u32) as i64),
                        _ => unreachable!("compiled from an arithmetic operator"),
                    };
                    let v = result.map_err(|e| self.arithmetic(fp + dst, e))?;
                    put_wide(&mut self.stack, fp + dst + 2 * i, v as u64);
                }
            }
            MiscOp::LNeg { dst, src, n } => {
                for i in 0..*n {
                    let v = l(&self.stack, fp + src + 2 * i)
                        .checked_neg()
                        .ok_or(ArithmeticError::Overflow)
                        .map_err(|e| self.arithmetic(fp + dst, e))?;
                    put_wide(&mut self.stack, fp + dst + 2 * i, v as u64);
                }
            }
            MiscOp::LMap1 {
                f: fop,
                dst,
                src,
                n,
            } => {
                for i in 0..*n {
                    let v = fop(l(s, fp + src + 2 * i));
                    put_wide(s, fp + dst + 2 * i, v as u64);
                }
            }
            MiscOp::LMap2 {
                f: fop,
                dst,
                a,
                sa,
                b,
                sb,
                n,
            } => {
                for i in 0..*n {
                    let v = fop(l(s, fp + a + 2 * i * sa), l(s, fp + b + 2 * i * sb));
                    put_wide(s, fp + dst + 2 * i, v as u64);
                }
            }
            MiscOp::LMap3 {
                f: fop,
                dst,
                a,
                sa,
                b,
                sb,
                c,
                sc,
                n,
            } => {
                for i in 0..*n {
                    let v = fop(
                        l(s, fp + a + 2 * i * sa),
                        l(s, fp + b + 2 * i * sb),
                        l(s, fp + c + 2 * i * sc),
                    );
                    put_wide(s, fp + dst + 2 * i, v as u64);
                }
            }
            MiscOp::LCmp { op, dst, a, b } => {
                let (a, b) = (l(s, fp + a), l(s, fp + b));
                let holds = match op {
                    BinaryOp::Less => a < b,
                    BinaryOp::LessEqual => a <= b,
                    BinaryOp::Greater => a > b,
                    _ => a >= b,
                };
                s[fp + dst] = holds as u32;
            }
            MiscOp::Convert {
                from,
                to,
                dst,
                src,
                n,
            } => {
                for i in 0..*n {
                    let at = fp + src + i * from.words();
                    let (float, integer) = match from {
                        Lane::Float => (f64::from(f(s[at])), None),
                        Lane::Double => (d(s, at), None),
                        Lane::Int => (0.0, Some(i64::from(s[at] as i32))),
                        Lane::Bool => (0.0, Some(i64::from(s[at] != 0))),
                        Lane::Long => (0.0, Some(l(s, at))),
                    };
                    let out = fp + dst + i * to.words();
                    match (to, integer) {
                        (Lane::Float, Some(v)) => s[out] = (v as f32).to_bits(),
                        (Lane::Float, None) => s[out] = (float as f32).to_bits(),
                        (Lane::Double, Some(v)) => put_wide(s, out, (v as f64).to_bits()),
                        (Lane::Double, None) => put_wide(s, out, float.to_bits()),
                        (Lane::Int, Some(v)) => s[out] = v as i32 as u32,
                        (Lane::Int, None) => s[out] = float as i32 as u32,
                        (Lane::Long, Some(v)) => put_wide(s, out, v as u64),
                        (Lane::Long, None) => put_wide(s, out, float as i64 as u64),
                        (Lane::Bool, Some(v)) => s[out] = u32::from(v != 0),
                        (Lane::Bool, None) => s[out] = u32::from(float != 0.0),
                    }
                }
            }
            MiscOp::FNeg { dst, src, n } => {
                for i in 0..*n {
                    s[fp + dst + i] = (-f(s[fp + src + i])).to_bits();
                }
            }
            MiscOp::INeg {
                dst,
                src,
                n,
                no_overflow,
            } => {
                if *no_overflow {
                    for i in 0..*n {
                        s[fp + dst + i] = (s[fp + src + i] as i32).wrapping_neg() as u32;
                    }
                } else {
                    for i in 0..*n {
                        let v = (self.stack[fp + src + i] as i32)
                            .checked_neg()
                            .ok_or(ArithmeticError::Overflow)
                            .map_err(|e| self.arithmetic(fp + dst, e))?;
                        self.stack[fp + dst + i] = v as u32;
                    }
                }
            }
            MiscOp::FBin {
                f: fop,
                dst,
                a,
                sa,
                b,
                sb,
                n,
            } => {
                for i in 0..*n {
                    s[fp + dst + i] = fop(f(s[fp + a + i * sa]), f(s[fp + b + i * sb])).to_bits();
                }
            }
            MiscOp::IBin {
                op,
                dst,
                a,
                sa,
                b,
                sb,
                n,
                no_overflow,
                safe_div_rem,
            } => {
                for i in 0..*n {
                    let (a, b) = (
                        self.stack[fp + a + i * sa] as i32,
                        self.stack[fp + b + i * sb] as i32,
                    );
                    let v = match op {
                        BinaryOp::Add if *no_overflow => a.wrapping_add(b),
                        BinaryOp::Sub if *no_overflow => a.wrapping_sub(b),
                        BinaryOp::Mul if *no_overflow => a.wrapping_mul(b),
                        BinaryOp::Div if *safe_div_rem => a.wrapping_div(b),
                        BinaryOp::Rem if *safe_div_rem => a.wrapping_rem(b),
                        BinaryOp::BitAnd => a & b,
                        BinaryOp::BitOr => a | b,
                        BinaryOp::BitXor => a ^ b,
                        BinaryOp::Shl => a.wrapping_shl(b as u32),
                        BinaryOp::Shr => a.wrapping_shr(b as u32),
                        BinaryOp::Ushr => (a as u32).wrapping_shr(b as u32) as i32,
                        _ => {
                            let result = match op {
                                BinaryOp::Add => a.checked_add(b).ok_or(ArithmeticError::Overflow),
                                BinaryOp::Sub => a.checked_sub(b).ok_or(ArithmeticError::Overflow),
                                BinaryOp::Mul => a.checked_mul(b).ok_or(ArithmeticError::Overflow),
                                BinaryOp::Div if b == 0 => Err(ArithmeticError::DivisionByZero),
                                BinaryOp::Div => a.checked_div(b).ok_or(ArithmeticError::Overflow),
                                BinaryOp::Rem if b == 0 => Err(ArithmeticError::DivisionByZero),
                                BinaryOp::Rem => a.checked_rem(b).ok_or(ArithmeticError::Overflow),
                                _ => unreachable!(),
                            };
                            result.map_err(|e| self.arithmetic(fp + dst, e))?
                        }
                    };
                    self.stack[fp + dst + i] = v as u32;
                }
            }
            MiscOp::FEq {
                dst,
                a,
                b,
                n,
                negate,
            } => {
                let equal = (0..*n).all(|i| f(s[fp + a + i]) == f(s[fp + b + i]));
                s[fp + dst] = (equal != *negate) as u32;
            }
            MiscOp::IEq {
                dst,
                a,
                b,
                n,
                negate,
            } => {
                let same = (0..*n).all(|i| s[fp + a + i] == s[fp + b + i]);
                s[fp + dst] = (same != *negate) as u32;
            }
            MiscOp::Map1 {
                f: fop,
                dst,
                src,
                n,
            } => {
                for i in 0..*n {
                    s[fp + dst + i] = fop(f(s[fp + src + i])).to_bits();
                }
            }
            MiscOp::Map2 {
                f: fop,
                dst,
                a,
                sa,
                b,
                sb,
                n,
            } => {
                for i in 0..*n {
                    s[fp + dst + i] = fop(f(s[fp + a + i * sa]), f(s[fp + b + i * sb])).to_bits();
                }
            }
            MiscOp::Map3 {
                f: fop,
                dst,
                a,
                sa,
                b,
                sb,
                c,
                sc,
                n,
            } => {
                for i in 0..*n {
                    s[fp + dst + i] = fop(
                        f(s[fp + a + i * sa]),
                        f(s[fp + b + i * sb]),
                        f(s[fp + c + i * sc]),
                    )
                    .to_bits();
                }
            }
            MiscOp::IMap1 {
                f: fop,
                dst,
                src,
                n,
            } => {
                for i in 0..*n {
                    s[fp + dst + i] = fop(s[fp + src + i] as i32) as u32;
                }
            }
            MiscOp::IMap2Checked { f: fop, dst, a, b } => {
                let v = fop(self.stack[fp + a] as i32, self.stack[fp + b] as i32)
                    .map_err(|e| self.arithmetic(fp + dst, e))?;
                self.stack[fp + dst] = v as u32;
            }
            MiscOp::IMap2 {
                f: fop,
                dst,
                a,
                sa,
                b,
                sb,
                n,
            } => {
                for i in 0..*n {
                    s[fp + dst + i] =
                        fop(s[fp + a + i * sa] as i32, s[fp + b + i * sb] as i32) as u32;
                }
            }
            MiscOp::IClamp {
                dst,
                v,
                low,
                sl,
                high,
                sh,
                n,
            } => {
                for i in 0..*n {
                    let (v, low, high) = (
                        s[fp + v + i] as i32,
                        s[fp + low + i * sl] as i32,
                        s[fp + high + i * sh] as i32,
                    );
                    s[fp + dst + i] = v.max(low).min(high) as u32;
                }
            }
            MiscOp::ToFloat { dst, src, n } => {
                for i in 0..*n {
                    s[fp + dst + i] = (s[fp + src + i] as i32 as f32).to_bits();
                }
            }
            MiscOp::ToInt { dst, src, n } => {
                for i in 0..*n {
                    s[fp + dst + i] = (f(s[fp + src + i]) as i32) as u32;
                }
            }
            MiscOp::LoopInitConstLarge {
                idx,
                limit,
                count,
                end,
            } => {
                s[fp + idx] = 0;
                s[fp + limit] = *count;
                if *count == 0 {
                    return Ok(Some(*end as usize));
                }
            }
            MiscOp::LoopInitBoundLarge {
                idx,
                limit,
                bound,
                max_count,
                end,
            } => {
                let times = (s[fp + bound] as i32).clamp(0, *max_count as i32) as u32;
                s[fp + idx] = 0;
                s[fp + limit] = times;
                if times == 0 {
                    return Ok(Some(*end as usize));
                }
            }
            MiscOp::EachCopyLarge { dst, n, src, idx } => {
                let k = s[fp + idx] as usize;
                let to = fp + dst + k * n;
                s.copy_within(fp + src..fp + src + n, to);
            }
            MiscOp::Lanes(meta) => {
                let at = self.at;
                let size = self.group.as_ref().expect("lanes run in a group").size;
                for lane in 0..size {
                    let group = self.group.as_mut().expect("lanes run in a group");
                    if group.failed[lane] {
                        continue;
                    }
                    group.lane = lane;
                    self.work = group.work[lane];
                    self.looked = group.looked[lane];
                    self.at = place(group.first + lane, program.domain);
                    self.failed_at.set(None);
                    let outcome =
                        self.run_range::<TRACE>(code, meta.start as usize, meta.end as usize, fp);
                    let group = self.group.as_mut().expect("lanes run in a group");
                    group.work[lane] = self.work;
                    group.looked[lane] = self.looked;
                    match outcome {
                        Ok(()) => {
                            let to = fp + meta.dst + lane * meta.n;
                            self.stack
                                .copy_within(fp + meta.result..fp + meta.result + meta.n, to);
                        }
                        Err(
                            error @ (ExecutionError::Arithmetic { .. }
                            | ExecutionError::Exhausted { .. }),
                        ) => {
                            group.failed[lane] = true;
                            if group.held.as_ref().is_none_or(|held| lane < held.lane) {
                                group.held = Some(Held {
                                    lane,
                                    error,
                                    failed_at: self.failed_at.get(),
                                });
                            }
                        }
                        Err(error) => {
                            self.at = at;
                            return Err(error);
                        }
                    }
                }
                self.at = at;
                self.work = 0;
                self.looked = 0;
                return Ok(Some(meta.end as usize));
            }
            MiscOp::Meet { dst, given } => {
                let group = self.group.as_mut().expect("a group meets");
                if let (Some(kept), Some((at, n))) = (group.given.as_mut(), given) {
                    kept.push(self.stack[fp + at..fp + at + n].to_vec());
                }
                if let Some(held) = group.held.take() {
                    self.failed_at.set(held.failed_at);
                    self.at = place(group.first + held.lane, program.domain);
                    return Err(held.error);
                }
                self.stack[fp + dst] = 1;
            }
            MiscOp::Lane { dst } => {
                s[fp + dst] = match (&self.group, &self.answers) {
                    (Some(group), _) => group.lane as u32,
                    (None, Some(answers)) => answers.lane as u32,
                    (None, None) => 0,
                };
            }
            MiscOp::Exchange { dst, lane, n } => {
                let answers = self
                    .answers
                    .as_mut()
                    .expect("a group's entry runs its lanes; only a traced lane exchanges");
                let at = answers.passed;
                answers.passed += 1;
                let Some(given) = answers.given.get(at) else {
                    return Err(ExecutionError::Device(
                        "a traced lane passed more exchanges than its group".into(),
                    ));
                };
                let size = answers.size as i64;
                let k = (i64::from(s[fp + lane] as i32)).rem_euclid(size) as usize;
                s[fp + dst..fp + dst + n].copy_from_slice(&given[k * n..(k + 1) * n]);
            }
            MiscOp::Coord { dst, n } => {
                for (i, axis) in self.at.iter().enumerate().take(*n) {
                    s[fp + dst + i] = (*axis as f32).to_bits();
                }
            }
            MiscOp::Extent { dst } => write_extent(s, fp + dst, program.domain),
            MiscOp::Time { dst } => s[fp + dst] = program.context.float_time().to_bits(),
            MiscOp::Clock { dst } => put_wide(s, fp + dst, program.context.time.to_bits()),
            MiscOp::Rate { dst } => s[fp + dst] = program.context.rate.to_bits(),
            MiscOp::Queued { dst } => s[fp + dst] = program.context.queued.min(i32::MAX as u32),
            MiscOp::Pointer { dst } => {
                let [x, y] = program.context.input.pointer;
                s[fp + dst] = x.to_bits();
                s[fp + dst + 1] = y.to_bits();
            }
            MiscOp::PointerDown { dst } => s[fp + dst] = program.context.input.pointer_down as u32,
            MiscOp::Key { dst, code } => {
                s[fp + dst] = program.context.input.key(s[fp + code] as i32) as u32;
            }
            MiscOp::Typed { dst, k } => {
                s[fp + dst] = program.context.input.typed(s[fp + k] as i32) as u32;
            }
            MiscOp::Button { dst, code } => {
                s[fp + dst] = program.context.input.button(s[fp + code] as i32) as u32;
            }
            MiscOp::Stick { dst, which } => {
                let [x, y] = program.context.input.stick(s[fp + which] as i32);
                s[fp + dst] = x.to_bits();
                s[fp + dst + 1] = y.to_bits();
            }
            MiscOp::Pads { dst } => s[fp + dst] = program.context.input.pads,
            MiscOp::Wheel { dst } => {
                let [x, y] = program.context.input.wheel;
                s[fp + dst] = x.to_bits();
                s[fp + dst + 1] = y.to_bits();
            }
            MiscOp::Window { dst } => {
                let [w, h] = program.context.window;
                s[fp + dst] = w.to_bits();
                s[fp + dst + 1] = h.to_bits();
            }
            MiscOp::Scale { dst } => s[fp + dst] = program.context.scale.to_bits(),
            MiscOp::Size { dst, input } => write_extent(s, fp + dst, program.inputs[*input].domain),
            MiscOp::Sample { dst, input, n } => {
                let view = &program.inputs[*input];
                let index = own_index(self.at, view.domain);
                let words = self.memories[*input].as_deref().unwrap_or(view.words);
                view.read(words, index, 0, &mut s[fp + dst..fp + dst + n]);
            }
            MiscOp::At {
                dst,
                input,
                address,
                kind,
                n,
            } => {
                let view = &program.inputs[*input];
                let index = address_index(s, fp + address, *kind, view.domain);
                let words = self.memories[*input].as_deref().unwrap_or(view.words);
                view.read(words, index, 0, &mut s[fp + dst..fp + dst + n]);
            }
            MiscOp::Part(meta) => {
                let view = &program.inputs[meta.input];
                let index = match meta.address {
                    Some((at, kind)) => address_index(s, fp + at, kind, view.domain),
                    None => own_index(self.at, view.domain),
                };
                let words = self.memories[meta.input].as_deref().unwrap_or(view.words);
                let mut offset = meta.base;
                for &(slot, count, stride) in &meta.steps {
                    let k = (s[fp + slot] as i32).clamp(0, count as i32 - 1) as usize;
                    offset += k * stride;
                }
                let first = offset.min(view.stride.saturating_sub(meta.n));
                view.read(
                    words,
                    index,
                    first,
                    &mut s[fp + meta.dst..fp + meta.dst + meta.n],
                );
            }
            MiscOp::Put {
                dst,
                input,
                address,
                kind,
                value,
                n,
            } => {
                let view = &program.inputs[*input];
                let written = fp + value;
                s.copy_within(written..written + n, fp + dst);
                let index = match kind {
                    Address::Int => {
                        let i = s[fp + address] as i32;
                        (i >= 0 && (i as usize) < view.domain.count()).then_some(i as usize)
                    }
                    _ => {
                        let addr = read_address(s, fp + address, *kind, 0.0);
                        let words = [addr[0].to_bits(), addr[1].to_bits(), addr[2].to_bits()];
                        crate::scatter_index(view.domain, &words)
                    }
                };
                if let (Some(index), Some(memory)) = (index, self.memories[*input].as_mut()) {
                    view.write(memory, index, &s[written..written + n]);
                }
            }
            MiscOp::Emit { dst, pair, n } => {
                if let Some(held) = self.held
                    && !held.take(n + 1)
                {
                    return Err(held.over());
                }
                let words = fp + pair;
                s.copy_within(words..words + n, fp + dst);
                self.emitted.extend_from_slice(&s[words..words + n]);
            }
            MiscOp::AtLinear {
                dst,
                input,
                position,
                kind,
                n,
            } => {
                let view = &program.inputs[*input];
                let address = read_address(s, fp + position, *kind, 0.5);
                let domain = view.domain;
                let axis = |v: f32, limit: u32| -> (usize, usize, f32) {
                    let (lower, upper, weight) = entelechy_rules::linear_axis(v, limit);
                    (lower as usize, upper as usize, weight)
                };
                let (x0, x1, fx) = axis(address[0], domain.width());
                let (y0, y1, fy) = axis(address[1], domain.height());
                let (z0, z1, fz) = axis(address[2], domain.depth());
                self.scratch.clear();
                self.scratch.resize(*n, 0.0);
                let (width, height) = (domain.width() as usize, domain.height() as usize);
                let words = self.memories[*input].as_deref().unwrap_or(view.words);
                for (corner, weight) in [
                    ((x0, y0, z0), (1.0 - fx) * (1.0 - fy) * (1.0 - fz)),
                    ((x1, y0, z0), fx * (1.0 - fy) * (1.0 - fz)),
                    ((x0, y1, z0), (1.0 - fx) * fy * (1.0 - fz)),
                    ((x1, y1, z0), fx * fy * (1.0 - fz)),
                    ((x0, y0, z1), (1.0 - fx) * (1.0 - fy) * fz),
                    ((x1, y0, z1), fx * (1.0 - fy) * fz),
                    ((x0, y1, z1), (1.0 - fx) * fy * fz),
                    ((x1, y1, z1), fx * fy * fz),
                ] {
                    if weight == 0.0 {
                        continue;
                    }
                    let (cx, cy, cz) = corner;
                    let index = (cz * height + cy) * width + cx;
                    for (k, slot) in self.scratch.iter_mut().enumerate() {
                        let word = match &view.narrow {
                            None => words[index * view.stride + k],
                            Some(schema) => schema.load(words, index, k),
                        };
                        *slot += f(word) * weight;
                    }
                }
                for (i, v) in self.scratch.iter().enumerate() {
                    self.stack[fp + dst + i] = v.to_bits();
                }
            }
            MiscOp::AtFiltered {
                dst,
                input,
                position,
                kind,
                repeat,
                lod,
                grad,
                n,
            } => {
                let view = &program.inputs[*input];
                let address = read_address(s, fp + position, *kind, 0.5);
                let lod_val = lod.map(|at| f(s[fp + at]));
                let grad_val = grad.map(|(dx, dy)| {
                    (
                        [f(s[fp + dx]), f(s[fp + dx + 1])],
                        [f(s[fp + dy]), f(s[fp + dy + 1])],
                    )
                });
                let out_slice = &mut self.stack[fp + dst..fp + dst + *n];
                if let Some(mem_words) = self.memories[*input].as_deref() {
                    let schema = view
                        .narrow
                        .clone()
                        .unwrap_or_else(|| view.field.schema().clone());
                    let tmp = entelechy_abi::FieldData::from_storage(
                        schema,
                        view.domain,
                        mem_words.to_vec(),
                    )
                    .expect("memory storage matches domain");
                    entelechy_abi::mip::sample_filtered(
                        &tmp, address, *repeat, lod_val, grad_val, out_slice,
                    );
                } else {
                    entelechy_abi::mip::sample_filtered(
                        view.field, address, *repeat, lod_val, grad_val, out_slice,
                    );
                }
            }
        }
        Ok(None)
    }
}
