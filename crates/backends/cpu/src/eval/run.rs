//! The flat bytecode machine: one frame per call on a contiguous word stack,
//! const-generic `TRACE` separation so hot execution pays zero tracing checks,
//! and hoisted frame slices inside a tight 16-byte instruction loop.

use entelechy_abi::Domain;

use crate::{ArithmeticError, ExecutionError};

use super::code::*;
use super::compile::*;

/// One call a traced run made: which function, and its frame as the
/// call left it.
pub(crate) struct CallRecord {
    pub(crate) function: usize,
    pub(crate) frame: Vec<u32>,
}

/// How many calls a trace records before it stops recording.
pub(crate) const CALL_RECORDS: usize = 256;

/// A group running its lanes: the lane running, each lane's work and work at
/// its last look, the lanes that failed and the lowest of them, held until
/// the stretch ends.
pub(crate) struct Group {
    pub(super) size: usize,
    pub(super) first: usize,
    pub(super) lane: usize,
    pub(super) work: Vec<u32>,
    pub(super) looked: Vec<u32>,
    pub(super) failed: Vec<bool>,
    pub(super) held: Option<Held>,
    pub(super) given: Option<Vec<Vec<u32>>>,
}

/// The lowest lane failed in a stretch, its failure and the word it was
/// writing.
pub(super) struct Held {
    pub(super) lane: usize,
    pub(super) error: ExecutionError,
    pub(super) failed_at: Option<usize>,
}

/// A traced lane's answers: what the lanes of its group gave at each
/// exchange, in order, `size` lanes each.
pub(crate) struct Answers {
    pub(crate) size: usize,
    pub(crate) lane: usize,
    pub(crate) given: Vec<Vec<u32>>,
    pub(crate) passed: usize,
}

/// The place of element `element` in `domain`, `x` fastest; past the end
/// the place a linear index reads back as that element.
pub(crate) fn place(element: usize, domain: Domain) -> [u32; 3] {
    let width = (domain.width() as usize).max(1);
    let height = (domain.height() as usize).max(1);
    let row = element / width;
    [
        (element % width) as u32,
        (row % height) as u32,
        (row / height) as u32,
    ]
}

/// Interpreter state for one thread: a stack of words holding every frame,
/// the memories' working copies, and optional trace records.
pub(crate) struct Machine<'p, 's> {
    pub(super) program: &'p Program<'s>,
    pub(super) group: Option<Group>,
    pub(crate) answers: Option<Answers>,
    pub(super) calls: Option<Vec<CallRecord>>,
    pub(super) calls_truncated: bool,
    pub(super) spent: Option<std::collections::BTreeMap<(Option<usize>, usize), u64>>,
    pub(super) within: Vec<usize>,
    pub(super) memories: Vec<Option<Vec<u32>>>,
    pub(super) emitted: Vec<u32>,
    pub(super) held: Option<&'p entelechy_rules::Held>,
    pub(super) stack: Vec<u32>,
    pub(super) sp: usize,
    pub(super) work: u32,
    pub(super) looked: u32,
    pub(super) left: u64,
    pub(super) at: [u32; 3],
    pub(super) scratch: Vec<f32>,
    pub(super) failed_at: std::cell::Cell<Option<usize>>,
    pub(crate) fault: Option<Fault>,
}

/// Where an element's run failed, for a trace to name.
#[derive(Clone, Debug)]
pub(crate) struct Fault {
    pub function: Option<usize>,
    pub word: usize,
    pub frame: Vec<u32>,
    pub entry_word: Option<usize>,
}

#[inline(always)]
pub(super) fn f(word: u32) -> f32 {
    f32::from_bits(word)
}

#[inline]
pub(super) fn wide(s: &[u32], at: usize) -> u64 {
    u64::from(s[at]) | u64::from(s[at + 1]) << 32
}

#[inline]
pub(super) fn put_wide(s: &mut [u32], at: usize, bits: u64) {
    s[at] = bits as u32;
    s[at + 1] = (bits >> 32) as u32;
}

#[inline]
pub(super) fn d(s: &[u32], at: usize) -> f64 {
    f64::from_bits(wide(s, at))
}

#[inline]
pub(super) fn l(s: &[u32], at: usize) -> i64 {
    wide(s, at) as i64
}

impl<'p, 's> Machine<'p, 's> {
    pub(crate) fn new(program: &'p Program<'s>) -> Self {
        let memories = program
            .inputs
            .iter()
            .zip(&program.memories)
            .map(|(view, memory)| memory.then(|| view.words.to_vec()))
            .collect();
        let initial = (program.code.entry.frame * 2).max(64);
        Self {
            program,
            group: None,
            answers: None,
            calls: None,
            calls_truncated: false,
            spent: None,
            within: Vec::new(),
            memories,
            emitted: Vec::new(),
            held: None,
            stack: vec![0; initial],
            sp: 0,
            work: 0,
            looked: 0,
            left: 0,
            at: [0; 3],
            scratch: Vec::new(),
            failed_at: std::cell::Cell::new(None),
            fault: None,
        }
    }

    pub(crate) fn hold(&mut self, held: &'p entelechy_rules::Held) {
        self.held = Some(held);
    }

    pub(crate) fn take_emitted(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.emitted)
    }

    #[inline]
    fn run_code_dispatch(&mut self, code: &Code, fp: usize) -> Result<(), ExecutionError> {
        if self.calls.is_some() {
            self.run_range::<true>(code, 0, code.code.len(), fp)
        } else {
            self.run_range::<false>(code, 0, code.code.len(), fp)
        }
    }

    /// Runs the entry point for one element and writes its results into `out`.
    pub(crate) fn run_entry_words(
        &mut self,
        at: [u32; 3],
        out: &mut [u32],
    ) -> Result<(), ExecutionError> {
        let entry = &self.program.code.entry;
        self.at = at;
        self.begin(entry.frame)?;
        if self.calls.is_some() {
            self.failed_at.set(None);
            self.fault = None;
            self.run_range::<true>(entry, 0, entry.code.len(), 0)?;
        } else {
            self.run_range::<false>(entry, 0, entry.code.len(), 0)?;
        }
        if let [r] = entry.results.as_slice() {
            out[..r.n].copy_from_slice(&self.stack[r.at..r.at + r.n]);
        } else {
            let mut cursor = 0;
            for result in &entry.results {
                out[cursor..cursor + result.n]
                    .copy_from_slice(&self.stack[result.at..result.at + result.n]);
                cursor += result.n;
            }
        }
        Ok(())
    }

    pub(crate) fn run_group(
        &mut self,
        group: usize,
        size: usize,
        out: &mut [u32],
        keep: bool,
    ) -> Result<Option<Vec<Vec<u32>>>, ExecutionError> {
        let first = group * size;
        self.work = 0;
        self.looked = 0;
        self.group = Some(Group {
            size,
            first,
            lane: 0,
            work: vec![0; size],
            looked: vec![0; size],
            failed: vec![false; size],
            held: None,
            given: keep.then(Vec::new),
        });
        let ran = self.run_entry_words(place(first, self.program.domain), out);
        let group = self.group.take().expect("set above");
        ran?;
        for work in group.work {
            self.work = work;
            self.keep_left()?;
        }
        Ok(group.given)
    }

    pub(crate) fn run_scan_step(
        &mut self,
        index: u32,
        carried: &[u32],
        out: &mut [u32],
    ) -> Result<(), ExecutionError> {
        let entry = &self.program.code.entry;
        self.at = [index, 0, 0];
        self.begin(entry.frame)?;
        self.stack[..carried.len()].copy_from_slice(carried);
        self.run_code_dispatch(entry, 0)?;
        let result = entry.results[0];
        out.copy_from_slice(&self.stack[result.at..result.at + result.n]);
        Ok(())
    }

    pub(crate) fn run_init_words(&mut self, out: &mut [u32]) -> Result<(), ExecutionError> {
        let init = self.program.code.init.as_ref().expect("a scan has an init");
        self.at = [0, 0, 0];
        self.begin(init.frame)?;
        self.run_code_dispatch(init, 0)?;
        let result = init.results[0];
        out.copy_from_slice(&self.stack[result.at..result.at + result.n]);
        Ok(())
    }

    pub(crate) fn run_merge_words(
        &mut self,
        a: &[u32],
        b: &[u32],
        out: &mut [u32],
    ) -> Result<(), ExecutionError> {
        let merge = self
            .program
            .code
            .merge
            .as_ref()
            .expect("a reduction has a merge");
        self.at = [0, 0, 0];
        self.begin(merge.frame)?;
        let (la, lb) = (merge.args[0], merge.args[1]);
        self.stack[la.at..la.at + la.n].copy_from_slice(a);
        self.stack[lb.at..lb.at + lb.n].copy_from_slice(b);
        self.run_code_dispatch(merge, 0)?;
        let result = merge.results[0];
        out.copy_from_slice(&self.stack[result.at..result.at + result.n]);
        Ok(())
    }

    pub(crate) fn record_calls(&mut self) {
        self.calls = Some(Vec::new());
        self.calls_truncated = false;
        self.spent = Some(Default::default());
        self.within.clear();
    }

    pub(crate) fn most_spent(&self) -> Option<(Option<usize>, usize)> {
        let spent = self.spent.as_ref()?;
        let most = spent.values().copied().max()?;
        spent
            .iter()
            .find(|(_, n)| **n == most)
            .map(|(place, _)| *place)
    }

    pub(crate) fn take_calls(&mut self) -> (Vec<CallRecord>, bool) {
        (self.calls.take().unwrap_or_default(), self.calls_truncated)
    }

    pub(crate) fn function_value(
        &self,
        function: usize,
        frame: &[u32],
        id: entelechy_ir::ValueId,
    ) -> Vec<u32> {
        let loc = self.program.code.functions[function].locs[id.0 as usize];
        frame[loc.at..loc.at + loc.n].to_vec()
    }

    pub(crate) fn function_result(&self, function: usize, frame: &[u32], index: usize) -> Vec<u32> {
        let loc = self.program.code.functions[function].results[index];
        frame[loc.at..loc.at + loc.n].to_vec()
    }

    pub(crate) fn failure(&self) -> Option<Fault> {
        match &self.fault {
            Some(fault) => Some(fault.clone()),
            None => self.failed_at.get().map(|word| Fault {
                function: None,
                word,
                frame: Vec::new(),
                entry_word: None,
            }),
        }
    }

    pub(crate) fn locs(&self, function: Option<usize>) -> Vec<(usize, usize)> {
        let code = match function {
            None => &self.program.code.entry,
            Some(f) => &self.program.code.functions[f],
        };
        code.locs.iter().map(|loc| (loc.at, loc.n)).collect()
    }

    pub(crate) fn clear_entry_frame(&mut self) {
        let frame = self.program.code.entry.frame;
        if self.stack.len() < frame {
            self.stack.resize(frame, 0);
        }
        self.stack[..frame].fill(0);
    }

    pub(crate) fn entry_value(&self, id: entelechy_ir::ValueId) -> Vec<u32> {
        let loc = self.program.code.entry.locs[id.0 as usize];
        self.stack[loc.at..loc.at + loc.n].to_vec()
    }

    pub(crate) fn entry_result(&self, index: usize) -> Vec<u32> {
        let loc = self.program.code.entry.results[index];
        self.stack[loc.at..loc.at + loc.n].to_vec()
    }

    pub(crate) fn take_memories(&mut self) -> Vec<(usize, Vec<u32>)> {
        self.memories
            .iter_mut()
            .enumerate()
            .filter_map(|(index, memory)| memory.take().map(|words| (index, words)))
            .collect()
    }

    #[inline]
    fn begin(&mut self, words: usize) -> Result<(), ExecutionError> {
        if self.program.budget.is_some() {
            self.keep_left()?;
        }
        if self.stack.len() < words {
            self.stack.resize(words, 0);
        }
        self.sp = words;
        Ok(())
    }

    fn keep_left(&mut self) -> Result<(), ExecutionError> {
        self.left += u64::from(self.work % entelechy_ir::WORK_BLOCK);
        self.work = 0;
        self.looked = 0;
        if self.left >= entelechy_rules::Run::LEFT_HANDED {
            self.hand_left()?;
        }
        Ok(())
    }

    fn hand_left(&mut self) -> Result<(), ExecutionError> {
        let left = std::mem::take(&mut self.left);
        match &self.program.run {
            Some(run) if run.settle(left) => Err(run.overrun()),
            _ => Ok(()),
        }
    }

    pub(crate) fn finish(&mut self) -> Result<(), ExecutionError> {
        if self.program.budget.is_some() {
            self.keep_left()?;
            self.hand_left()?;
        }
        Ok(())
    }

    fn look(&mut self) -> Result<(), ExecutionError> {
        let (Some(budget), Some(run)) = (self.program.budget, &self.program.run) else {
            return Ok(());
        };
        if self.work > budget {
            return Err(self.exhausted(budget));
        }
        let filled = self.work / entelechy_ir::WORK_BLOCK - self.looked / entelechy_ir::WORK_BLOCK;
        self.looked = self.work;
        if filled > 0 && run.spend(filled) {
            return Err(run.overrun());
        }
        Ok(())
    }

    #[cold]
    fn exhausted(&self, budget: u32) -> ExecutionError {
        let [x, y, z] = self.at;
        ExecutionError::Exhausted {
            x,
            y: z * self.program.domain.height() + y,
            budget,
        }
    }

    #[cold]
    fn past_budget(&self, error: ExecutionError, word: usize) -> ExecutionError {
        if matches!(error, ExecutionError::Exhausted { .. }) && self.failed_at.get().is_none() {
            self.failed_at.set(Some(word));
        }
        error
    }

    #[cold]
    pub(super) fn arithmetic(&self, word: usize, error: ArithmeticError) -> ExecutionError {
        if self.failed_at.get().is_none() {
            self.failed_at.set(Some(word));
        }
        let [x, y, z] = self.at;
        ExecutionError::Arithmetic {
            x,
            y: z * self.program.domain.height() + y,
            error,
        }
    }

    /// Hot flat dispatch loop over `code.code[start..end]`.
    pub(super) fn run_range<const TRACE: bool>(
        &mut self,
        code: &Code,
        start: usize,
        end: usize,
        fp: usize,
    ) -> Result<(), ExecutionError> {
        let ops = &code.code;
        let program = self.program;
        let frame_end = fp + code.frame;
        let mut pc = start;

        while pc < end {
            let op = ops[pc];
            pc += 1;
            let frame = &mut self.stack[fp..frame_end];

            match op {
                Op::Nop => {}
                Op::Const1 { dst, word } => {
                    frame[dst as usize] = word;
                }
                Op::Const2 { dst, w0, w1 } => {
                    let d = dst as usize;
                    frame[d] = w0;
                    frame[d + 1] = w1;
                }
                Op::ConstPool { n, dst, off } => {
                    let d = dst as usize;
                    let o = off as usize;
                    let len = n as usize;
                    frame[d..d + len].copy_from_slice(&code.words_pool[o..o + len]);
                }
                Op::Param1 { dst, at } => {
                    frame[dst as usize] = program.params[at as usize];
                }
                Op::ParamN { n, dst, at } => {
                    let d = dst as usize;
                    let a = at as usize;
                    let len = n as usize;
                    frame[d..d + len].copy_from_slice(&program.params[a..a + len]);
                }
                Op::Copy1 { dst, src } => {
                    frame[dst as usize] = frame[src as usize];
                }
                Op::Copy2 { dst, src } => {
                    let (d, s) = (dst as usize, src as usize);
                    let (w0, w1) = (frame[s], frame[s + 1]);
                    frame[d] = w0;
                    frame[d + 1] = w1;
                }
                Op::Copy3 { dst, src } => {
                    let (d, s) = (dst as usize, src as usize);
                    let (w0, w1, w2) = (frame[s], frame[s + 1], frame[s + 2]);
                    frame[d] = w0;
                    frame[d + 1] = w1;
                    frame[d + 2] = w2;
                }
                Op::Copy4 { dst, src } => {
                    let (d, s) = (dst as usize, src as usize);
                    let (w0, w1, w2, w3) = (frame[s], frame[s + 1], frame[s + 2], frame[s + 3]);
                    frame[d] = w0;
                    frame[d + 1] = w1;
                    frame[d + 2] = w2;
                    frame[d + 3] = w3;
                }
                Op::CopyN { n, dst, src } => {
                    let (d, s, len) = (dst as usize, src as usize, n as usize);
                    frame.copy_within(s..s + len, d);
                }
                Op::Vec2Build { dst, x, y } => {
                    let d = dst as usize;
                    let (vx, vy) = (frame[x as usize], frame[y as usize]);
                    frame[d] = vx;
                    frame[d + 1] = vy;
                }
                Op::Vec3Build { dst, x, y, z } => {
                    let d = dst as usize;
                    let (vx, vy, vz) = (frame[x as usize], frame[y as usize], frame[z as usize]);
                    frame[d] = vx;
                    frame[d + 1] = vy;
                    frame[d + 2] = vz;
                }
                Op::Vec4Build { dst, x, y, z, w } => {
                    let d = dst as usize;
                    let (vx, vy, vz, vw) = (
                        frame[x as usize],
                        frame[y as usize],
                        frame[z as usize],
                        frame[w as usize],
                    );
                    frame[d] = vx;
                    frame[d + 1] = vy;
                    frame[d + 2] = vz;
                    frame[d + 3] = vw;
                }

                // --- Scalar f32 inline ops ---
                Op::FAdd1 { dst, a, b } => {
                    frame[dst as usize] = (f(frame[a as usize]) + f(frame[b as usize])).to_bits();
                }
                Op::FSub1 { dst, a, b } => {
                    frame[dst as usize] = (f(frame[a as usize]) - f(frame[b as usize])).to_bits();
                }
                Op::FMul1 { dst, a, b } => {
                    frame[dst as usize] = (f(frame[a as usize]) * f(frame[b as usize])).to_bits();
                }
                Op::FDiv1 { dst, a, b } => {
                    frame[dst as usize] = (f(frame[a as usize]) / f(frame[b as usize])).to_bits();
                }
                Op::FRem1 { dst, a, b } => {
                    frame[dst as usize] = (f(frame[a as usize]) % f(frame[b as usize])).to_bits();
                }
                Op::FAddImm1 { dst, a, bits } => {
                    frame[dst as usize] = (f(frame[a as usize]) + f(bits)).to_bits();
                }
                Op::FSubImm1 { dst, a, bits } => {
                    frame[dst as usize] = (f(frame[a as usize]) - f(bits)).to_bits();
                }
                Op::FMulImm1 { dst, a, bits } => {
                    frame[dst as usize] = (f(frame[a as usize]) * f(bits)).to_bits();
                }
                Op::FDivImm1 { dst, a, bits } => {
                    frame[dst as usize] = (f(frame[a as usize]) / f(bits)).to_bits();
                }
                Op::FMulAdd1 { dst, a, b, c } => {
                    frame[dst as usize] = (f(frame[a as usize]) * f(frame[b as usize])
                        + f(frame[c as usize]))
                    .to_bits();
                }
                Op::FMulSub1 { dst, a, b, c } => {
                    frame[dst as usize] = (f(frame[a as usize]) * f(frame[b as usize])
                        - f(frame[c as usize]))
                    .to_bits();
                }
                Op::FSubMul1 { dst, a, b, c } => {
                    frame[dst as usize] = (f(frame[c as usize])
                        - f(frame[a as usize]) * f(frame[b as usize]))
                    .to_bits();
                }
                Op::FFma1 { dst, a, b, c } => {
                    frame[dst as usize] = f(frame[a as usize])
                        .mul_add(f(frame[b as usize]), f(frame[c as usize]))
                        .to_bits();
                }
                Op::FNeg1 { dst, src } => {
                    frame[dst as usize] = (-f(frame[src as usize])).to_bits();
                }
                Op::FAbs1 { dst, src } => {
                    frame[dst as usize] = f(frame[src as usize]).abs().to_bits();
                }
                Op::FSqrt1 { dst, src } => {
                    frame[dst as usize] = f(frame[src as usize]).sqrt().to_bits();
                }
                Op::FFloor1 { dst, src } => {
                    frame[dst as usize] = f(frame[src as usize]).floor().to_bits();
                }
                Op::FCeil1 { dst, src } => {
                    frame[dst as usize] = f(frame[src as usize]).ceil().to_bits();
                }
                Op::FFract1 { dst, src } => {
                    let v = f(frame[src as usize]);
                    frame[dst as usize] = (v - v.floor()).to_bits();
                }
                Op::FMin1 { dst, a, b } => {
                    frame[dst as usize] =
                        entelechy_rules::min_f32(f(frame[a as usize]), f(frame[b as usize]))
                            .to_bits();
                }
                Op::FMax1 { dst, a, b } => {
                    frame[dst as usize] =
                        entelechy_rules::max_f32(f(frame[a as usize]), f(frame[b as usize]))
                            .to_bits();
                }
                Op::FClamp1 { dst, v, lo, hi } => {
                    let r = entelechy_rules::min_f32(
                        entelechy_rules::max_f32(f(frame[v as usize]), f(frame[lo as usize])),
                        f(frame[hi as usize]),
                    );
                    frame[dst as usize] = r.to_bits();
                }
                Op::FMix1 { dst, a, b, t } => {
                    let (va, vb, vt) = (
                        f(frame[a as usize]),
                        f(frame[b as usize]),
                        f(frame[t as usize]),
                    );
                    frame[dst as usize] = (va + (vb - va) * vt).to_bits();
                }
                Op::FSmoothstep1 { dst, lo, hi, x } => {
                    let (l, h, vx) = (
                        f(frame[lo as usize]),
                        f(frame[hi as usize]),
                        f(frame[x as usize]),
                    );
                    let t = entelechy_rules::min_f32(
                        entelechy_rules::max_f32((vx - l) / (h - l), 0.0),
                        1.0,
                    );
                    frame[dst as usize] = (t * t * (3.0 - 2.0 * t)).to_bits();
                }
                Op::FStep1 { dst, edge, x } => {
                    frame[dst as usize] = (if f(frame[x as usize]) >= f(frame[edge as usize]) {
                        1.0f32
                    } else {
                        0.0f32
                    })
                    .to_bits();
                }
                Op::FSin1 { dst, src } => {
                    frame[dst as usize] =
                        entelechy_ir::math::sin_f32(f(frame[src as usize])).to_bits();
                }
                Op::FCos1 { dst, src } => {
                    frame[dst as usize] =
                        entelechy_ir::math::cos_f32(f(frame[src as usize])).to_bits();
                }
                Op::FExp1 { dst, src } => {
                    frame[dst as usize] =
                        entelechy_ir::math::exp_f32(f(frame[src as usize])).to_bits();
                }
                Op::FLog1 { dst, src } => {
                    frame[dst as usize] =
                        entelechy_ir::math::log_f32(f(frame[src as usize])).to_bits();
                }
                Op::FPow1 { dst, a, b } => {
                    frame[dst as usize] =
                        entelechy_ir::math::pow_f32(f(frame[a as usize]), f(frame[b as usize]))
                            .to_bits();
                }
                Op::FAtan2 { dst, y, x } => {
                    frame[dst as usize] =
                        entelechy_ir::math::atan2_f32(f(frame[y as usize]), f(frame[x as usize]))
                            .to_bits();
                }

                // --- Unrolled Vec2 / Vec3 / Vec4 float ops ---
                Op::FAdd2 { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let r0 = (f(frame[a]) + f(frame[b])).to_bits();
                    let r1 = (f(frame[a + 1]) + f(frame[b + 1])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                }
                Op::FSub2 { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let r0 = (f(frame[a]) - f(frame[b])).to_bits();
                    let r1 = (f(frame[a + 1]) - f(frame[b + 1])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                }
                Op::FMul2 { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let r0 = (f(frame[a]) * f(frame[b])).to_bits();
                    let r1 = (f(frame[a + 1]) * f(frame[b + 1])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                }
                Op::FDiv2 { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let r0 = (f(frame[a]) / f(frame[b])).to_bits();
                    let r1 = (f(frame[a + 1]) / f(frame[b + 1])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                }
                Op::FMulS2 { dst, v, s } => {
                    let (d, v) = (dst as usize, v as usize);
                    let sc = f(frame[s as usize]);
                    let r0 = (f(frame[v]) * sc).to_bits();
                    let r1 = (f(frame[v + 1]) * sc).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                }
                Op::FAddS2 { dst, v, s } => {
                    let (d, v) = (dst as usize, v as usize);
                    let sc = f(frame[s as usize]);
                    let r0 = (f(frame[v]) + sc).to_bits();
                    let r1 = (f(frame[v + 1]) + sc).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                }
                Op::FSubS2 { dst, v, s } => {
                    let (d, v) = (dst as usize, v as usize);
                    let sc = f(frame[s as usize]);
                    let r0 = (f(frame[v]) - sc).to_bits();
                    let r1 = (f(frame[v + 1]) - sc).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                }
                Op::FAdd3 { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let r0 = (f(frame[a]) + f(frame[b])).to_bits();
                    let r1 = (f(frame[a + 1]) + f(frame[b + 1])).to_bits();
                    let r2 = (f(frame[a + 2]) + f(frame[b + 2])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                }
                Op::FSub3 { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let r0 = (f(frame[a]) - f(frame[b])).to_bits();
                    let r1 = (f(frame[a + 1]) - f(frame[b + 1])).to_bits();
                    let r2 = (f(frame[a + 2]) - f(frame[b + 2])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                }
                Op::FMul3 { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let r0 = (f(frame[a]) * f(frame[b])).to_bits();
                    let r1 = (f(frame[a + 1]) * f(frame[b + 1])).to_bits();
                    let r2 = (f(frame[a + 2]) * f(frame[b + 2])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                }
                Op::FDiv3 { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let r0 = (f(frame[a]) / f(frame[b])).to_bits();
                    let r1 = (f(frame[a + 1]) / f(frame[b + 1])).to_bits();
                    let r2 = (f(frame[a + 2]) / f(frame[b + 2])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                }
                Op::FMulS3 { dst, v, s } => {
                    let (d, v) = (dst as usize, v as usize);
                    let sc = f(frame[s as usize]);
                    let r0 = (f(frame[v]) * sc).to_bits();
                    let r1 = (f(frame[v + 1]) * sc).to_bits();
                    let r2 = (f(frame[v + 2]) * sc).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                }
                Op::FAddS3 { dst, v, s } => {
                    let (d, v) = (dst as usize, v as usize);
                    let sc = f(frame[s as usize]);
                    let r0 = (f(frame[v]) + sc).to_bits();
                    let r1 = (f(frame[v + 1]) + sc).to_bits();
                    let r2 = (f(frame[v + 2]) + sc).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                }
                Op::FSubS3 { dst, v, s } => {
                    let (d, v) = (dst as usize, v as usize);
                    let sc = f(frame[s as usize]);
                    let r0 = (f(frame[v]) - sc).to_bits();
                    let r1 = (f(frame[v + 1]) - sc).to_bits();
                    let r2 = (f(frame[v + 2]) - sc).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                }
                Op::FNeg3 { dst, src } => {
                    let (d, s) = (dst as usize, src as usize);
                    let r0 = (-f(frame[s])).to_bits();
                    let r1 = (-f(frame[s + 1])).to_bits();
                    let r2 = (-f(frame[s + 2])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                }
                Op::FMulAdd3 { dst, a, b, c } => {
                    let (d, a, b, c) = (dst as usize, a as usize, b as usize, c as usize);
                    let r0 = (f(frame[a]) * f(frame[b]) + f(frame[c])).to_bits();
                    let r1 = (f(frame[a + 1]) * f(frame[b + 1]) + f(frame[c + 1])).to_bits();
                    let r2 = (f(frame[a + 2]) * f(frame[b + 2]) + f(frame[c + 2])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                }
                Op::FMulAddS3 { dst, v, s, c } => {
                    let (d, v, c) = (dst as usize, v as usize, c as usize);
                    let sc = f(frame[s as usize]);
                    let r0 = (f(frame[v]) * sc + f(frame[c])).to_bits();
                    let r1 = (f(frame[v + 1]) * sc + f(frame[c + 1])).to_bits();
                    let r2 = (f(frame[v + 2]) * sc + f(frame[c + 2])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                }
                Op::FAdd4 { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let r0 = (f(frame[a]) + f(frame[b])).to_bits();
                    let r1 = (f(frame[a + 1]) + f(frame[b + 1])).to_bits();
                    let r2 = (f(frame[a + 2]) + f(frame[b + 2])).to_bits();
                    let r3 = (f(frame[a + 3]) + f(frame[b + 3])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                    frame[d + 3] = r3;
                }
                Op::FSub4 { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let r0 = (f(frame[a]) - f(frame[b])).to_bits();
                    let r1 = (f(frame[a + 1]) - f(frame[b + 1])).to_bits();
                    let r2 = (f(frame[a + 2]) - f(frame[b + 2])).to_bits();
                    let r3 = (f(frame[a + 3]) - f(frame[b + 3])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                    frame[d + 3] = r3;
                }
                Op::FMul4 { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let r0 = (f(frame[a]) * f(frame[b])).to_bits();
                    let r1 = (f(frame[a + 1]) * f(frame[b + 1])).to_bits();
                    let r2 = (f(frame[a + 2]) * f(frame[b + 2])).to_bits();
                    let r3 = (f(frame[a + 3]) * f(frame[b + 3])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                    frame[d + 3] = r3;
                }
                Op::FDiv4 { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let r0 = (f(frame[a]) / f(frame[b])).to_bits();
                    let r1 = (f(frame[a + 1]) / f(frame[b + 1])).to_bits();
                    let r2 = (f(frame[a + 2]) / f(frame[b + 2])).to_bits();
                    let r3 = (f(frame[a + 3]) / f(frame[b + 3])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                    frame[d + 3] = r3;
                }
                Op::FMulS4 { dst, v, s } => {
                    let (d, v) = (dst as usize, v as usize);
                    let sc = f(frame[s as usize]);
                    let r0 = (f(frame[v]) * sc).to_bits();
                    let r1 = (f(frame[v + 1]) * sc).to_bits();
                    let r2 = (f(frame[v + 2]) * sc).to_bits();
                    let r3 = (f(frame[v + 3]) * sc).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                    frame[d + 3] = r3;
                }
                Op::FMulAdd4 { dst, a, b, c } => {
                    let (d, a, b, c) = (dst as usize, a as usize, b as usize, c as usize);
                    let r0 = (f(frame[a]) * f(frame[b]) + f(frame[c])).to_bits();
                    let r1 = (f(frame[a + 1]) * f(frame[b + 1]) + f(frame[c + 1])).to_bits();
                    let r2 = (f(frame[a + 2]) * f(frame[b + 2]) + f(frame[c + 2])).to_bits();
                    let r3 = (f(frame[a + 3]) * f(frame[b + 3]) + f(frame[c + 3])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                    frame[d + 3] = r3;
                }
                Op::FMulAddS4 { dst, v, s, c } => {
                    let (d, v, c) = (dst as usize, v as usize, c as usize);
                    let sc = f(frame[s as usize]);
                    let r0 = (f(frame[v]) * sc + f(frame[c])).to_bits();
                    let r1 = (f(frame[v + 1]) * sc + f(frame[c + 1])).to_bits();
                    let r2 = (f(frame[v + 2]) * sc + f(frame[c + 2])).to_bits();
                    let r3 = (f(frame[v + 3]) * sc + f(frame[c + 3])).to_bits();
                    frame[d] = r0;
                    frame[d + 1] = r1;
                    frame[d + 2] = r2;
                    frame[d + 3] = r3;
                }

                // --- Scalar i32 inline ops (proved fast + checked + immediates) ---
                Op::IAdd1Fast { dst, a, b } => {
                    frame[dst as usize] = frame[a as usize].wrapping_add(frame[b as usize]);
                }
                Op::ISub1Fast { dst, a, b } => {
                    frame[dst as usize] = frame[a as usize].wrapping_sub(frame[b as usize]);
                }
                Op::IMul1Fast { dst, a, b } => {
                    frame[dst as usize] = frame[a as usize].wrapping_mul(frame[b as usize]);
                }
                Op::IDiv1Fast { dst, a, b } => {
                    frame[dst as usize] =
                        (frame[a as usize] as i32).wrapping_div(frame[b as usize] as i32) as u32;
                }
                Op::IRem1Fast { dst, a, b } => {
                    frame[dst as usize] =
                        (frame[a as usize] as i32).wrapping_rem(frame[b as usize] as i32) as u32;
                }
                Op::INeg1Fast { dst, src } => {
                    frame[dst as usize] = (frame[src as usize] as i32).wrapping_neg() as u32;
                }
                Op::IAddImmFast { dst, a, imm } => {
                    frame[dst as usize] = (frame[a as usize] as i32).wrapping_add(imm) as u32;
                }
                Op::IAddImmChk { dst, a, imm } => {
                    let av = frame[a as usize] as i32;
                    if let Some(v) = av.checked_add(imm) {
                        frame[dst as usize] = v as u32;
                    } else {
                        return Err(self.arithmetic(fp + dst as usize, ArithmeticError::Overflow));
                    }
                }
                Op::IMulImmFast { dst, a, imm } => {
                    frame[dst as usize] = (frame[a as usize] as i32).wrapping_mul(imm) as u32;
                }
                Op::IAdd1Chk { dst, a, b } => {
                    let (av, bv) = (frame[a as usize] as i32, frame[b as usize] as i32);
                    if let Some(v) = av.checked_add(bv) {
                        frame[dst as usize] = v as u32;
                    } else {
                        return Err(self.arithmetic(fp + dst as usize, ArithmeticError::Overflow));
                    }
                }
                Op::ISub1Chk { dst, a, b } => {
                    let (av, bv) = (frame[a as usize] as i32, frame[b as usize] as i32);
                    if let Some(v) = av.checked_sub(bv) {
                        frame[dst as usize] = v as u32;
                    } else {
                        return Err(self.arithmetic(fp + dst as usize, ArithmeticError::Overflow));
                    }
                }
                Op::IMul1Chk { dst, a, b } => {
                    let (av, bv) = (frame[a as usize] as i32, frame[b as usize] as i32);
                    if let Some(v) = av.checked_mul(bv) {
                        frame[dst as usize] = v as u32;
                    } else {
                        return Err(self.arithmetic(fp + dst as usize, ArithmeticError::Overflow));
                    }
                }
                Op::IDiv1Chk { dst, a, b } => {
                    let (av, bv) = (frame[a as usize] as i32, frame[b as usize] as i32);
                    if bv == 0 {
                        return Err(
                            self.arithmetic(fp + dst as usize, ArithmeticError::DivisionByZero)
                        );
                    }
                    if let Some(v) = av.checked_div(bv) {
                        frame[dst as usize] = v as u32;
                    } else {
                        return Err(self.arithmetic(fp + dst as usize, ArithmeticError::Overflow));
                    }
                }
                Op::IRem1Chk { dst, a, b } => {
                    let (av, bv) = (frame[a as usize] as i32, frame[b as usize] as i32);
                    if bv == 0 {
                        return Err(
                            self.arithmetic(fp + dst as usize, ArithmeticError::DivisionByZero)
                        );
                    }
                    if let Some(v) = av.checked_rem(bv) {
                        frame[dst as usize] = v as u32;
                    } else {
                        return Err(self.arithmetic(fp + dst as usize, ArithmeticError::Overflow));
                    }
                }
                Op::INeg1Chk { dst, src } => {
                    let av = frame[src as usize] as i32;
                    if let Some(v) = av.checked_neg() {
                        frame[dst as usize] = v as u32;
                    } else {
                        return Err(self.arithmetic(fp + dst as usize, ArithmeticError::Overflow));
                    }
                }
                Op::IBitAnd1 { dst, a, b } => {
                    frame[dst as usize] = frame[a as usize] & frame[b as usize];
                }
                Op::IBitOr1 { dst, a, b } => {
                    frame[dst as usize] = frame[a as usize] | frame[b as usize];
                }
                Op::IBitXor1 { dst, a, b } => {
                    frame[dst as usize] = frame[a as usize] ^ frame[b as usize];
                }
                Op::IShl1 { dst, a, b } => {
                    frame[dst as usize] =
                        (frame[a as usize] as i32).wrapping_shl(frame[b as usize]) as u32;
                }
                Op::IShr1 { dst, a, b } => {
                    frame[dst as usize] =
                        (frame[a as usize] as i32).wrapping_shr(frame[b as usize]) as u32;
                }
                Op::IUshr1 { dst, a, b } => {
                    frame[dst as usize] = frame[a as usize].wrapping_shr(frame[b as usize]);
                }
                Op::IBitAndImm { dst, a, imm } => {
                    frame[dst as usize] = frame[a as usize] & imm;
                }
                Op::IBitOrImm { dst, a, imm } => {
                    frame[dst as usize] = frame[a as usize] | imm;
                }
                Op::IBitXorImm { dst, a, imm } => {
                    frame[dst as usize] = frame[a as usize] ^ imm;
                }
                Op::IShlImm { dst, a, imm } => {
                    frame[dst as usize] = (frame[a as usize] as i32).wrapping_shl(imm) as u32;
                }
                Op::IShrImm { dst, a, imm } => {
                    frame[dst as usize] = (frame[a as usize] as i32).wrapping_shr(imm) as u32;
                }
                Op::IUshrImm { dst, a, imm } => {
                    frame[dst as usize] = frame[a as usize].wrapping_shr(imm);
                }
                Op::IMin1 { dst, a, b } => {
                    frame[dst as usize] =
                        (frame[a as usize] as i32).min(frame[b as usize] as i32) as u32;
                }
                Op::IMax1 { dst, a, b } => {
                    frame[dst as usize] =
                        (frame[a as usize] as i32).max(frame[b as usize] as i32) as u32;
                }
                Op::IAbs1 { dst, src } => {
                    frame[dst as usize] = (frame[src as usize] as i32).wrapping_abs() as u32;
                }
                Op::IClamp1 { dst, v, lo, hi } => {
                    let vv = frame[v as usize] as i32;
                    let lv = frame[lo as usize] as i32;
                    let hv = frame[hi as usize] as i32;
                    frame[dst as usize] = vv.max(lv).min(hv) as u32;
                }
                Op::Not1 { dst, src } => {
                    frame[dst as usize] = u32::from(frame[src as usize] == 0);
                }
                Op::And1 { dst, a, b } => {
                    frame[dst as usize] =
                        u32::from(frame[a as usize] != 0 && frame[b as usize] != 0);
                }
                Op::Or1 { dst, a, b } => {
                    frame[dst as usize] =
                        u32::from(frame[a as usize] != 0 || frame[b as usize] != 0);
                }
                Op::ToFloat1 { dst, src } => {
                    frame[dst as usize] = (frame[src as usize] as i32 as f32).to_bits();
                }
                Op::ToInt1 { dst, src } => {
                    frame[dst as usize] = (f(frame[src as usize]) as i32) as u32;
                }

                // --- Scalar comparisons ---
                Op::ICmpLt1 { dst, a, b } => {
                    frame[dst as usize] =
                        u32::from((frame[a as usize] as i32) < (frame[b as usize] as i32));
                }
                Op::ICmpLe1 { dst, a, b } => {
                    frame[dst as usize] =
                        u32::from((frame[a as usize] as i32) <= (frame[b as usize] as i32));
                }
                Op::ICmpGt1 { dst, a, b } => {
                    frame[dst as usize] =
                        u32::from((frame[a as usize] as i32) > (frame[b as usize] as i32));
                }
                Op::ICmpGe1 { dst, a, b } => {
                    frame[dst as usize] =
                        u32::from((frame[a as usize] as i32) >= (frame[b as usize] as i32));
                }
                Op::IEq1 { dst, a, b } => {
                    frame[dst as usize] = u32::from(frame[a as usize] == frame[b as usize]);
                }
                Op::INe1 { dst, a, b } => {
                    frame[dst as usize] = u32::from(frame[a as usize] != frame[b as usize]);
                }
                Op::IEqImm1 { dst, a, imm } => {
                    frame[dst as usize] = u32::from((frame[a as usize] as i32) == imm);
                }
                Op::INeImm1 { dst, a, imm } => {
                    frame[dst as usize] = u32::from((frame[a as usize] as i32) != imm);
                }
                Op::ICmpLtImm1 { dst, a, imm } => {
                    frame[dst as usize] = u32::from((frame[a as usize] as i32) < imm);
                }
                Op::ICmpGeImm1 { dst, a, imm } => {
                    frame[dst as usize] = u32::from((frame[a as usize] as i32) >= imm);
                }
                Op::FCmpLt1 { dst, a, b } => {
                    frame[dst as usize] = u32::from(f(frame[a as usize]) < f(frame[b as usize]));
                }
                Op::FCmpLe1 { dst, a, b } => {
                    frame[dst as usize] = u32::from(f(frame[a as usize]) <= f(frame[b as usize]));
                }
                Op::FCmpGt1 { dst, a, b } => {
                    frame[dst as usize] = u32::from(f(frame[a as usize]) > f(frame[b as usize]));
                }
                Op::FCmpGe1 { dst, a, b } => {
                    frame[dst as usize] = u32::from(f(frame[a as usize]) >= f(frame[b as usize]));
                }
                Op::FEq1 { dst, a, b } => {
                    frame[dst as usize] = u32::from(f(frame[a as usize]) == f(frame[b as usize]));
                }
                Op::FNe1 { dst, a, b } => {
                    frame[dst as usize] = u32::from(f(frame[a as usize]) != f(frame[b as usize]));
                }

                // --- Flat control flow & O(1) match dispatch ---
                Op::Jump { target } => {
                    pc = target as usize;
                }
                Op::JumpIfFalse { cond, target } => {
                    if frame[cond as usize] == 0 {
                        pc = target as usize;
                    }
                }
                Op::JumpIfTrue { cond, target } => {
                    if frame[cond as usize] != 0 {
                        pc = target as usize;
                    }
                }
                Op::JmpIfIEqImmFalse { a, imm, target } => {
                    if (frame[a as usize] as i32) != imm {
                        pc = target as usize;
                    }
                }
                Op::JmpIfINeImmFalse { a, imm, target } => {
                    if (frame[a as usize] as i32) == imm {
                        pc = target as usize;
                    }
                }
                Op::JmpIfILtImmFalse { a, imm, target } => {
                    if (frame[a as usize] as i32) >= imm {
                        pc = target as usize;
                    }
                }
                Op::JmpIfIGeImmFalse { a, imm, target } => {
                    if (frame[a as usize] as i32) < imm {
                        pc = target as usize;
                    }
                }
                Op::Select1 { dst, cond, a, b } => {
                    frame[dst as usize] = if frame[cond as usize] != 0 {
                        frame[a as usize]
                    } else {
                        frame[b as usize]
                    };
                }
                Op::JmpIfILtFalse { a, b, target } => {
                    if (frame[a as usize] as i32) >= (frame[b as usize] as i32) {
                        pc = target as usize;
                    }
                }
                Op::JmpIfILeFalse { a, b, target } => {
                    if (frame[a as usize] as i32) > (frame[b as usize] as i32) {
                        pc = target as usize;
                    }
                }
                Op::JmpIfIGtFalse { a, b, target } => {
                    if (frame[a as usize] as i32) <= (frame[b as usize] as i32) {
                        pc = target as usize;
                    }
                }
                Op::JmpIfIGeFalse { a, b, target } => {
                    if (frame[a as usize] as i32) < (frame[b as usize] as i32) {
                        pc = target as usize;
                    }
                }
                Op::JmpIfIEqFalse { a, b, target } => {
                    if frame[a as usize] != frame[b as usize] {
                        pc = target as usize;
                    }
                }
                Op::JmpIfINeFalse { a, b, target } => {
                    if frame[a as usize] == frame[b as usize] {
                        pc = target as usize;
                    }
                }
                Op::JmpIfFLtFalse { a, b, target } => {
                    let ok = f(frame[a as usize]) < f(frame[b as usize]);
                    if !ok {
                        pc = target as usize;
                    }
                }
                Op::JmpIfFLeFalse { a, b, target } => {
                    let ok = f(frame[a as usize]) <= f(frame[b as usize]);
                    if !ok {
                        pc = target as usize;
                    }
                }
                Op::JmpIfFGtFalse { a, b, target } => {
                    let ok = f(frame[a as usize]) > f(frame[b as usize]);
                    if !ok {
                        pc = target as usize;
                    }
                }
                Op::JmpIfFGeFalse { a, b, target } => {
                    let ok = f(frame[a as usize]) >= f(frame[b as usize]);
                    if !ok {
                        pc = target as usize;
                    }
                }
                Op::JumpTable { scrutinee, table } => {
                    let val = frame[scrutinee as usize] as i32;
                    let jt = &code.jump_tables[table as usize];
                    let offset = val.wrapping_sub(jt.lo) as u32 as usize;
                    pc = if offset < jt.targets.len() {
                        jt.targets[offset] as usize
                    } else {
                        jt.default_pc as usize
                    };
                }
                Op::SparseMatch { scrutinee, table } => {
                    let val = frame[scrutinee as usize] as i32;
                    let sm = &code.sparse_matches[table as usize];
                    pc = match sm.entries.binary_search_by_key(&val, |(k, _)| *k) {
                        Ok(i) => sm.entries[i].1 as usize,
                        Err(_) => sm.default_pc as usize,
                    };
                }
                Op::ConstTable1 {
                    dst,
                    scrutinee,
                    table,
                } => {
                    let val = frame[scrutinee as usize] as i32;
                    let ct = &code.const_tables[table as usize];
                    let idx = val.wrapping_sub(ct.lo) as u32;
                    let slot = if idx < ct.span { idx } else { ct.span };
                    frame[dst as usize] = code.words_pool[(ct.data_off + slot) as usize];
                }
                Op::ConstTableN {
                    dst,
                    scrutinee,
                    table,
                } => {
                    let val = frame[scrutinee as usize] as i32;
                    let ct = &code.const_tables[table as usize];
                    let idx = val.wrapping_sub(ct.lo) as u32;
                    let slot = if idx < ct.span { idx } else { ct.span } as usize;
                    let stride = ct.stride as usize;
                    let src_off = ct.data_off as usize + slot * stride;
                    let d = dst as usize;
                    frame[d..d + stride]
                        .copy_from_slice(&code.words_pool[src_off..src_off + stride]);
                }

                // --- Flat loops & work accounting ---
                Op::LoopInitConst {
                    idx,
                    limit,
                    count,
                    end: loop_end,
                } => {
                    frame[idx as usize] = 0;
                    frame[limit as usize] = count;
                    if count == 0 {
                        pc = loop_end as usize;
                    }
                }
                Op::LoopInitBound {
                    idx,
                    limit,
                    bound,
                    meta,
                } => {
                    let lb = &code.loop_bounds[meta as usize];
                    let times = (frame[bound as usize] as i32).clamp(0, lb.max_count as i32) as u32;
                    frame[idx as usize] = 0;
                    frame[limit as usize] = times;
                    if times == 0 {
                        pc = lb.end_pc as usize;
                    }
                }
                Op::LoopNext { idx, limit, body } => {
                    let next = frame[idx as usize].wrapping_add(1);
                    frame[idx as usize] = next;
                    if next < frame[limit as usize] {
                        pc = body as usize;
                    }
                }
                Op::EachCopy { dst, n, src, idx } => {
                    let len = n as usize;
                    let s = src as usize;
                    let to = dst as usize + frame[idx as usize] as usize * len;
                    frame.copy_within(s..s + len, to);
                }
                Op::SpendSlot { dst, ran } => {
                    let iterations = frame[ran as usize];
                    frame[dst as usize] = iterations;
                    self.work = self.work.saturating_add(iterations);
                    if TRACE && let Some(spent) = &mut self.spent {
                        *spent
                            .entry((self.within.last().copied(), dst as usize))
                            .or_default() += u64::from(iterations);
                    }
                }
                Op::LookBudget { dst, fault_slot } => {
                    if let Err(err) = self.look() {
                        return Err(if fault_slot != u32::MAX {
                            self.past_budget(err, fp + fault_slot as usize)
                        } else {
                            err
                        });
                    }
                    self.stack[fp + dst as usize] = 0;
                }

                // --- Function calls ---
                Op::Call { meta } => {
                    let cm = &code.calls[meta as usize];
                    let fn_idx = cm.function as usize;
                    let callee = &program.code.functions[fn_idx];
                    let base = self.sp;
                    let need = base + callee.frame;
                    if self.stack.len() < need {
                        self.stack.resize(need, 0);
                    }
                    let arg_start = cm.args_start as usize;
                    let arg_end = arg_start + cm.args_len as usize;
                    for (arg, param) in code.call_args[arg_start..arg_end].iter().zip(&callee.args)
                    {
                        if arg.n == 1 {
                            self.stack[base + param.at] = self.stack[fp + arg.at];
                        } else {
                            self.stack
                                .copy_within(fp + arg.at..fp + arg.at + arg.n, base + param.at);
                        }
                    }
                    self.sp = need;
                    if TRACE && self.spent.is_some() {
                        self.within.push(fn_idx);
                    }
                    let ran = self.run_range::<TRACE>(callee, 0, callee.code.len(), base);
                    if TRACE && self.spent.is_some() {
                        self.within.pop();
                    }
                    if let Err(error) = ran {
                        if let Some(word) = self.failed_at.get() {
                            if self.fault.is_none() && word >= base {
                                self.fault = Some(Fault {
                                    function: Some(fn_idx),
                                    word: word - base,
                                    frame: self.stack[base..base + callee.frame].to_vec(),
                                    entry_word: None,
                                });
                            }
                            if fp == 0
                                && let Some(fault) = &mut self.fault
                            {
                                fault.entry_word = Some(cm.dst as usize);
                            }
                        } else if cm.fault_slot != u32::MAX {
                            return Err(self.past_budget(error, fp + cm.fault_slot as usize));
                        }
                        return Err(error);
                    }
                    if TRACE && let Some(records) = &mut self.calls {
                        if records.len() < CALL_RECORDS {
                            records.push(CallRecord {
                                function: fn_idx,
                                frame: self.stack[base..base + callee.frame].to_vec(),
                            });
                        } else {
                            self.calls_truncated = true;
                        }
                    }
                    let result = callee.results[0];
                    let dst = cm.dst as usize;
                    let n = cm.n as usize;
                    if n == 1 {
                        self.stack[fp + dst] = self.stack[base + result.at];
                    } else {
                        self.stack
                            .copy_within(base + result.at..base + result.at + n, fp + dst);
                    }
                    self.sp = base;
                }

                // --- Fast specialized Field / Memory & Context ops ---
                Op::AtRows1 { input, dst, addr } => {
                    let view = &program.inputs[input as usize];
                    let last = view.domain.count() as i32 - 1;
                    let idx = (frame[addr as usize] as i32).clamp(0, last) as usize;
                    frame[dst as usize] = view.read1(view.words, idx, 0);
                }
                Op::AtRows1InBounds { input, dst, addr } => {
                    let view = &program.inputs[input as usize];
                    let idx = frame[addr as usize] as usize;
                    frame[dst as usize] = view.read1(view.words, idx, 0);
                }
                Op::AtMemRows1 { input, dst, addr } => {
                    let inp = input as usize;
                    let view = &program.inputs[inp];
                    let last = view.domain.count() as i32 - 1;
                    let idx = (frame[addr as usize] as i32).clamp(0, last) as usize;
                    let words = self.memories[inp].as_deref().unwrap_or(view.words);
                    frame[dst as usize] = view.read1(words, idx, 0);
                }
                Op::AtMemRows1InBounds { input, dst, addr } => {
                    let inp = input as usize;
                    let view = &program.inputs[inp];
                    let idx = frame[addr as usize] as usize;
                    let words = self.memories[inp].as_deref().unwrap_or(view.words);
                    frame[dst as usize] = view.read1(words, idx, 0);
                }
                Op::AtGrid1 { input, dst, addr } => {
                    let view = &program.inputs[input as usize];
                    let a = addr as usize;
                    let w = view.domain.width();
                    let h = view.domain.height();
                    let cx = entelechy_rules::clamp_axis(f(frame[a]), w);
                    let cy = entelechy_rules::clamp_axis(f(frame[a + 1]), h);
                    let idx = (cy * w + cx) as usize;
                    frame[dst as usize] = view.read1(view.words, idx, 0);
                }
                Op::AtGrid2 { input, dst, addr } => {
                    let view = &program.inputs[input as usize];
                    let a = addr as usize;
                    let w = view.domain.width();
                    let h = view.domain.height();
                    let cx = entelechy_rules::clamp_axis(f(frame[a]), w);
                    let cy = entelechy_rules::clamp_axis(f(frame[a + 1]), h);
                    let idx = (cy * w + cx) as usize;
                    let d = dst as usize;
                    view.read(view.words, idx, 0, &mut frame[d..d + 2]);
                }
                Op::AtGrid4 { input, dst, addr } => {
                    let view = &program.inputs[input as usize];
                    let a = addr as usize;
                    let w = view.domain.width();
                    let h = view.domain.height();
                    let cx = entelechy_rules::clamp_axis(f(frame[a]), w);
                    let cy = entelechy_rules::clamp_axis(f(frame[a + 1]), h);
                    let idx = (cy * w + cx) as usize;
                    let d = dst as usize;
                    view.read(view.words, idx, 0, &mut frame[d..d + 4]);
                }
                Op::Size2 { input, dst } => {
                    let dom = program.inputs[input as usize].domain;
                    let d = dst as usize;
                    frame[d] = (dom.width() as f32).to_bits();
                    frame[d + 1] = (dom.height() as f32).to_bits();
                }
                Op::PutMemRows1 {
                    input,
                    dst,
                    addr,
                    val,
                } => {
                    let inp = input as usize;
                    let view = &program.inputs[inp];
                    let word = frame[val as usize];
                    frame[dst as usize] = word;
                    let idx = frame[addr as usize] as i32;
                    if idx >= 0
                        && (idx as usize) < view.domain.count()
                        && let Some(memory) = self.memories[inp].as_mut()
                    {
                        match &view.narrow {
                            None => memory[idx as usize] = word,
                            Some(schema) => schema.store(memory, idx as usize, 0, word),
                        }
                    }
                }
                Op::PartRowsOffset1 {
                    input,
                    offset,
                    dst,
                    addr,
                } => {
                    let view = &program.inputs[input as usize];
                    let last = view.domain.count() as i32 - 1;
                    let idx = (frame[addr as usize] as i32).clamp(0, last) as usize;
                    let first = (offset as usize).min(view.stride.saturating_sub(1));
                    frame[dst as usize] = view.read1(view.words, idx, first);
                }
                Op::Sample1 { input, dst } => {
                    let view = &program.inputs[input as usize];
                    let idx = own_index(self.at, view.domain);
                    frame[dst as usize] = view.read1(view.words, idx, 0);
                }
                Op::Sample4 { input, dst } => {
                    let view = &program.inputs[input as usize];
                    let idx = own_index(self.at, view.domain);
                    let d = dst as usize;
                    view.read(view.words, idx, 0, &mut frame[d..d + 4]);
                }
                Op::Coord2 { dst } => {
                    let d = dst as usize;
                    frame[d] = (self.at[0] as f32).to_bits();
                    frame[d + 1] = (self.at[1] as f32).to_bits();
                }
                Op::Coord3 { dst } => {
                    let d = dst as usize;
                    frame[d] = (self.at[0] as f32).to_bits();
                    frame[d + 1] = (self.at[1] as f32).to_bits();
                    frame[d + 2] = (self.at[2] as f32).to_bits();
                }
                Op::Element { dst } => {
                    let [x, y, z] = self.at;
                    let domain = program.domain;
                    frame[dst as usize] = (z * domain.height() + y) * domain.width() + x;
                }
                Op::ScanIndex { dst } => {
                    frame[dst as usize] = self.at[0];
                }
                Op::Count { input, dst } => {
                    frame[dst as usize] = program.inputs[input as usize].domain.count() as u32;
                }

                // --- Cold / generic / 64-bit / rare operations ---
                Op::Misc { idx } => {
                    if let Some(next_pc) = self.step_misc::<TRACE>(code, idx as usize, fp)? {
                        pc = next_pc;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Writes a domain's extent as the value its shape is addressed with.
pub(super) fn write_extent(stack: &mut [u32], at: usize, domain: Domain) {
    match domain {
        Domain::Rows(n) => stack[at] = n,
        Domain::Grid(w, h) => {
            stack[at] = (w as f32).to_bits();
            stack[at + 1] = (h as f32).to_bits();
        }
        Domain::Volume(w, h, d) => {
            stack[at] = (w as f32).to_bits();
            stack[at + 1] = (h as f32).to_bits();
            stack[at + 2] = (d as f32).to_bits();
        }
    }
}

#[inline]
pub(super) fn own_index([x, y, z]: [u32; 3], domain: Domain) -> usize {
    linear(
        domain,
        [
            x.min(domain.width() - 1),
            y.min(domain.height() - 1),
            z.min(domain.depth() - 1),
        ],
    )
}

#[inline]
pub(super) fn address_index(stack: &[u32], at: usize, kind: Address, domain: Domain) -> usize {
    match kind {
        Address::Int => {
            let last = domain.count() as i32 - 1;
            (stack[at] as i32).clamp(0, last) as usize
        }
        _ => linear(
            domain,
            clamp_address(domain, read_address(stack, at, kind, 0.0)),
        ),
    }
}

pub(super) fn read_address(stack: &[u32], at: usize, kind: Address, rest: f32) -> [f32; 3] {
    match kind {
        Address::Int => [stack[at] as i32 as f32, rest, rest],
        Address::Float => [f(stack[at]), rest, rest],
        Address::Vec2 => [f(stack[at]), f(stack[at + 1]), rest],
        Address::Vec3 => [f(stack[at]), f(stack[at + 1]), f(stack[at + 2])],
    }
}

pub(super) fn clamp_address(domain: Domain, address: [f32; 3]) -> [u32; 3] {
    [
        entelechy_rules::clamp_axis(address[0], domain.width()),
        entelechy_rules::clamp_axis(address[1], domain.height()),
        entelechy_rules::clamp_axis(address[2], domain.depth()),
    ]
}

pub(super) fn linear(domain: Domain, [x, y, z]: [u32; 3]) -> usize {
    ((z * domain.height() + y) * domain.width() + x) as usize
}
