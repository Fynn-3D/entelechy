//! Sound $2n \times 2n$ Antoine Miné Integer Octagon Difference-Bound Matrix (DBM).
//!
//! Tracks linear integer invariants of the form $\pm x \pm y \le c$ and $\pm x \le c$
//! over IR `ValueId`s, input field counts (`count(input)`), and active loop indices.
//! Used by [`super::interp::IntervalInterp`] alongside path-sensitive intervals and
//! function summaries to prove relational bounds (`0 <= i < count(src)`, `0 <= i < N`,
//! `a < b`, `denom != 0`) for both `.entc` proof certificates and JIT/GPU check elision.

use std::collections::HashMap;

use crate::ValueId;

/// Upper bound on distinct integer variables tracked in a single active octagon
/// (keeps worst-case strong closure strictly bounded and fast on large Kernels).
const MAX_OCT_VARS: usize = 48;

/// Sentinel infinity chosen so summing two finite bounds never overflows `i64`.
const OCT_INF: i64 = i64::MAX / 4;

/// A symbolic integer variable tracked by [`Octagon`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum OctVar {
    /// An IR `Int` instruction value.
    Value(ValueId),
    /// Element count (`count(input)`) of input port `u32`.
    Count(u32),
    /// Active `Op::Loop` / `Op::Each` iteration index at nesting depth `usize`.
    LoopIndex(usize),
}

/// Canonical $2n \times 2n$ integer octagon DBM.
///
/// Variable $v$ occupies row/column indices $2v$ ($+v$) and $2v + 1$ ($-v$).
/// Matrix entry `m[a * d + b] = c` encodes $\text{var}(b) - \text{var}(a) \le c$:
/// - `x - y <= c`: `a = 2y`, `b = 2x` (coherently `a' = 2x+1`, `b' = 2y+1`)
/// - `x + y <= c`: `a = 2y+1`, `b = 2x` (coherently `a' = 2x+1`, `b' = 2y`)
/// - `-x - y <= c`: `a = 2y`, `b = 2x+1` (coherently `a' = 2x`, `b' = 2y+1`)
/// - `x <= u` ($2x \le 2u$): `a = 2x+1`, `b = 2x`, `c = 2u`
/// - `x >= l` ($-2x \le -2l$): `a = 2x`, `b = 2x+1`, `c = -2l`
#[derive(Clone, Debug)]
pub(super) struct Octagon {
    vars: Vec<OctVar>,
    index: HashMap<OctVar, usize>,
    /// Flat `(2n) x (2n)` matrix (`d = vars.len() * 2`).
    m: Vec<i64>,
    bottom: bool,
    /// Bitmask of vertices whose incident edges were tightened since the last
    /// closure (`d <= 2 * MAX_OCT_VARS = 96 < 128`).
    dirty_pivots: u128,
    /// Bitmask of vertices whose unary diagonal bound `m[i][i^1]` tightened
    /// since the last strong closure.
    unary_dirty: u128,
}

impl Default for Octagon {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn sat_add(a: i64, b: i64) -> i64 {
    if a >= OCT_INF || b >= OCT_INF {
        return OCT_INF;
    }
    let sum = a.saturating_add(b);
    sum.clamp(-OCT_INF, OCT_INF)
}

#[inline]
fn sat_double(v: i64) -> Option<i64> {
    let doubled = v.checked_mul(2)?;
    if doubled.abs() < OCT_INF {
        Some(doubled)
    } else {
        None
    }
}

#[inline]
fn div_floor_2(v: i64) -> i64 {
    v.div_euclid(2)
}

impl Octagon {
    pub(super) fn new() -> Self {
        Self {
            vars: Vec::new(),
            index: HashMap::new(),
            m: Vec::new(),
            bottom: false,
            dirty_pivots: 0,
            unary_dirty: 0,
        }
    }

    #[inline]
    pub(super) fn contains(&self, var: OctVar) -> bool {
        self.index.contains_key(&var)
    }

    pub(super) fn is_bottom(&mut self) -> bool {
        self.close();
        self.bottom
    }

    fn ensure_var(&mut self, var: OctVar) -> Option<usize> {
        if let Some(&id) = self.index.get(&var) {
            return Some(id);
        }
        if self.vars.len() >= MAX_OCT_VARS {
            return None;
        }
        let old_n = self.vars.len();
        let old_d = old_n * 2;
        let new_n = old_n + 1;
        let new_d = new_n * 2;

        let mut next = vec![OCT_INF; new_d * new_d];
        for r in 0..old_d {
            let src = &self.m[r * old_d..r * old_d + old_d];
            let dst = &mut next[r * new_d..r * new_d + old_d];
            dst.copy_from_slice(src);
        }
        next[old_d * new_d + old_d] = 0;
        next[(old_d + 1) * new_d + (old_d + 1)] = 0;

        self.m = next;
        self.vars.push(var);
        self.index.insert(var, old_n);
        Some(old_n)
    }

    #[inline]
    fn dim(&self) -> usize {
        self.vars.len() * 2
    }

    fn tighten(&mut self, a: usize, b: usize, c: i64) {
        if self.bottom || c >= OCT_INF {
            return;
        }
        let d = self.dim();
        let clamped = c.max(-OCT_INF);
        let mut changed = false;
        let idx = a * d + b;
        if clamped < self.m[idx] {
            self.m[idx] = clamped;
            changed = true;
        }
        let ca = b ^ 1;
        let cb = a ^ 1;
        let cidx = ca * d + cb;
        if clamped < self.m[cidx] {
            self.m[cidx] = clamped;
            changed = true;
        }
        if changed {
            self.dirty_pivots |= (1u128 << a) | (1u128 << b) | (1u128 << ca) | (1u128 << cb);
            if b == (a ^ 1) {
                self.unary_dirty |= (1u128 << a) | (1u128 << b);
            }
        }
    }

    /// Runs sparse incremental Floyd-Warshall over tightened pivots followed by
    /// Miné integer tightening and strong closure, detecting unsatisfiable
    /// (bottom) states in $O(|P| \cdot \text{nnz})$ instead of dense $O(d^3)$.
    pub(super) fn close(&mut self) {
        if self.bottom || (self.dirty_pivots == 0 && self.unary_dirty == 0) {
            return;
        }
        let d = self.dim();
        let mut col_k: Vec<(usize, i64)> = Vec::new();
        let mut row_k: Vec<(usize, i64)> = Vec::new();

        // 1. Incremental shortest-path closure over all tightened endpoint pivots.
        // Because `self.m` was already strongly (and thus shortest-path) closed
        // prior to the newly tightened edges, any strictly shorter path must pass
        // through at least one endpoint in `dirty_pivots`.
        let mut pivots = self.dirty_pivots;
        self.dirty_pivots = 0;
        let mut unary_dirty = self.unary_dirty;
        self.unary_dirty = 0;

        while pivots != 0 {
            let k = pivots.trailing_zeros() as usize;
            pivots &= pivots - 1;
            if k >= d {
                continue;
            }
            let k_row = k * d;
            col_k.clear();
            row_k.clear();
            for i in 0..d {
                if i != k {
                    let mik = self.m[i * d + k];
                    if mik < OCT_INF {
                        col_k.push((i, mik));
                    }
                    let mkj = self.m[k_row + i];
                    if mkj < OCT_INF {
                        row_k.push((i, mkj));
                    }
                }
            }
            if col_k.is_empty() || row_k.is_empty() {
                continue;
            }
            for &(i, mik) in &col_k {
                let i_row = i * d;
                let i_opp = i ^ 1;
                for &(j, mkj) in &row_k {
                    let cand = sat_add(mik, mkj);
                    let cell = &mut self.m[i_row + j];
                    if cand < *cell {
                        *cell = cand;
                        if i == j && cand < 0 {
                            self.bottom = true;
                            return;
                        }
                        if j == i_opp {
                            unary_dirty |= (1u128 << i) | (1u128 << j);
                        }
                    }
                }
            }
        }

        // 2. Integer tightening on unary diagonals: M[i^1][i] = 2 * floor(M[i^1][i] / 2),
        //    plus immediate bottom detection.
        for i in 0..d {
            if self.m[i * d + i] < 0 {
                self.bottom = true;
                return;
            }
            let opp = i ^ 1;
            let cell = &mut self.m[opp * d + i];
            if *cell < OCT_INF {
                let even = div_floor_2(*cell).saturating_mul(2);
                if even < *cell {
                    *cell = even;
                    unary_dirty |= (1u128 << opp) | (1u128 << i);
                }
            }
        }
        // Check unary contradictions `M[i][i^1] + M[i^1][i] < 0` in O(d).
        for v in 0..self.vars.len() {
            let p = 2 * v;
            let n = p + 1;
            let u_pn = self.m[p * d + n];
            let u_np = self.m[n * d + p];
            if u_pn < OCT_INF && u_np < OCT_INF && sat_add(u_pn, u_np) < 0 {
                self.bottom = true;
                return;
            }
        }

        // 3. Strong closure strengthening:
        //    M[i][j] = min(M[i][j], floor((M[i][i^1] + M[j^1][j]) / 2)).
        //    Only pairs with at least one newly tightened unary bound can improve.
        if unary_dirty != 0 {
            let mut finite_i: Vec<(usize, i64, bool)> = Vec::new();
            let mut finite_j: Vec<(usize, i64, bool)> = Vec::new();
            for i in 0..d {
                let dirty_i = ((unary_dirty >> i) & 1) != 0;
                let u_i = self.m[i * d + (i ^ 1)];
                if u_i < OCT_INF {
                    finite_i.push((i, u_i, dirty_i));
                }
                let u_j = self.m[(i ^ 1) * d + i];
                if u_j < OCT_INF {
                    finite_j.push((i, u_j, dirty_i));
                }
            }
            for &(i, u_i, dirty_i) in &finite_i {
                let i_row = i * d;
                for &(j, u_j, dirty_j) in &finite_j {
                    if !dirty_i && !dirty_j {
                        continue;
                    }
                    let sum = sat_add(u_i, u_j);
                    if sum < OCT_INF {
                        let strong = div_floor_2(sum);
                        let cell = &mut self.m[i_row + j];
                        if strong < *cell {
                            *cell = strong;
                            if i == j && strong < 0 {
                                self.bottom = true;
                                return;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Adds $v \le hi$.
    pub(super) fn add_le(&mut self, var: OctVar, hi: i64) {
        if self.bottom {
            return;
        }
        let Some(c) = sat_double(hi) else {
            return;
        };
        if let Some(id) = self.ensure_var(var) {
            self.tighten(2 * id + 1, 2 * id, c);
        }
    }

    /// Adds $v \ge lo$.
    pub(super) fn add_ge(&mut self, var: OctVar, lo: i64) {
        if self.bottom {
            return;
        }
        let Some(neg_lo) = lo.checked_neg() else {
            return;
        };
        let Some(c) = sat_double(neg_lo) else {
            return;
        };
        if let Some(id) = self.ensure_var(var) {
            self.tighten(2 * id, 2 * id + 1, c);
        }
    }

    /// Fixes $v = c$.
    pub(super) fn set_const(&mut self, var: OctVar, c: i64) {
        self.add_ge(var, c);
        self.add_le(var, c);
    }

    /// Adds $a - b \le c$.
    pub(super) fn add_diff_le(&mut self, a: OctVar, b: OctVar, c: i64) {
        if self.bottom || c.abs() >= OCT_INF {
            return;
        }
        if a == b {
            if c < 0 {
                self.bottom = true;
                self.dirty_pivots = 0;
                self.unary_dirty = 0;
            }
            return;
        }
        let (Some(ia), Some(ib)) = (self.ensure_var(a), self.ensure_var(b)) else {
            return;
        };
        // var(2*ia) - var(2*ib) = a - b <= c
        self.tighten(2 * ib, 2 * ia, c);
    }

    /// Adds $a + b \le c$.
    pub(super) fn add_sum_le(&mut self, a: OctVar, b: OctVar, c: i64) {
        if self.bottom || c.abs() >= OCT_INF {
            return;
        }
        let (Some(ia), Some(ib)) = (self.ensure_var(a), self.ensure_var(b)) else {
            return;
        };
        // var(2*ia) - var(2*ib + 1) = a - (-b) = a + b <= c
        self.tighten(2 * ib + 1, 2 * ia, c);
    }

    /// Adds $a + b \ge lo$ (i.e. $-a - b \le -lo$).
    pub(super) fn add_sum_ge(&mut self, a: OctVar, b: OctVar, lo: i64) {
        if self.bottom {
            return;
        }
        let Some(c) = lo.checked_neg() else {
            return;
        };
        if c.abs() >= OCT_INF {
            return;
        }
        let (Some(ia), Some(ib)) = (self.ensure_var(a), self.ensure_var(b)) else {
            return;
        };
        // var(2*ia + 1) - var(2*ib) = -a - b <= -lo
        self.tighten(2 * ib, 2 * ia + 1, c);
    }

    /// Encodes $dst = src + offset$.
    pub(super) fn set_eq_offset(&mut self, dst: OctVar, src: OctVar, offset: i64) {
        if let Some(neg) = offset.checked_neg() {
            self.add_diff_le(dst, src, offset);
            self.add_diff_le(src, dst, neg);
        }
    }

    /// Encodes $dst = offset - src$ (i.e. $dst + src = offset$).
    pub(super) fn set_neg_offset(&mut self, dst: OctVar, src: OctVar, offset: i64) {
        self.add_sum_le(dst, src, offset);
        self.add_sum_ge(dst, src, offset);
    }

    /// Projects out all constraints mentioning `var` after preserving implied
    /// relations among remaining variables via closure.
    #[allow(dead_code)]
    pub(super) fn forget(&mut self, var: OctVar) {
        if self.bottom {
            return;
        }
        self.close();
        let Some(&id) = self.index.get(&var) else {
            return;
        };
        let d = self.dim();
        let p = 2 * id;
        let n = p + 1;
        for k in 0..d {
            self.m[k * d + p] = OCT_INF;
            self.m[p * d + k] = OCT_INF;
            self.m[k * d + n] = OCT_INF;
            self.m[n * d + k] = OCT_INF;
        }
        self.m[p * d + p] = 0;
        self.m[n * d + n] = 0;
    }

    /// Sound upper bound (path join) of two octagons over their common variables.
    #[allow(dead_code)]
    pub(super) fn join(&mut self, other: &mut Self) -> Self {
        self.close();
        other.close();
        if self.bottom {
            return other.clone();
        }
        if other.bottom {
            return self.clone();
        }
        let mut out = Self::new();
        for &v in &self.vars {
            if other.index.contains_key(&v) {
                let _ = out.ensure_var(v);
            }
        }
        let od = out.dim();
        let sd = self.dim();
        let td = other.dim();
        for (i, &vi) in out.vars.iter().enumerate() {
            let si = self.index[&vi];
            let ti = other.index[&vi];
            for (j, &vj) in out.vars.iter().enumerate() {
                let sj = self.index[&vj];
                let tj = other.index[&vj];
                for pi in 0..2 {
                    for pj in 0..2 {
                        let a = self.m[(2 * si + pi) * sd + (2 * sj + pj)];
                        let b = other.m[(2 * ti + pi) * td + (2 * tj + pj)];
                        out.m[(2 * i + pi) * od + (2 * j + pj)] = a.max(b);
                    }
                }
            }
        }
        out
    }

    /// Tightest integer `[lo, hi]` bounds implied for `var`.
    pub(super) fn bounds(&mut self, var: OctVar) -> (Option<i64>, Option<i64>) {
        let Some(&id) = self.index.get(&var) else {
            return (None, None);
        };
        self.close();
        if self.bottom {
            return (None, None);
        }
        let d = self.dim();
        let p = 2 * id;
        let n = p + 1;
        let hi_raw = self.m[n * d + p];
        let lo_raw = self.m[p * d + n];
        let hi = (hi_raw < OCT_INF).then(|| div_floor_2(hi_raw));
        let lo = (lo_raw < OCT_INF).then(|| -div_floor_2(lo_raw));
        (lo, hi)
    }

    /// Whether the octagon proves $a - b \le c$.
    pub(super) fn proves_diff_le(&mut self, a: OctVar, b: OctVar, c: i64) -> bool {
        self.close();
        if self.bottom {
            return true;
        }
        if a == b {
            return c >= 0;
        }
        let (Some(&ia), Some(&ib)) = (self.index.get(&a), self.index.get(&b)) else {
            return false;
        };
        let d = self.dim();
        let cell = self.m[(2 * ib) * d + (2 * ia)];
        cell < OCT_INF && cell <= c
    }

    /// Whether the octagon proves $a < b$ (i.e. $a - b \le -1$).
    pub(super) fn proves_lt(&mut self, a: OctVar, b: OctVar) -> bool {
        self.proves_diff_le(a, b, -1)
    }

    /// Whether the octagon proves $lo \le idx$ and $idx < hi$.
    pub(super) fn proves_in_range(&mut self, idx: OctVar, lo: i64, hi_exclusive: OctVar) -> bool {
        self.close();
        if self.bottom {
            return true;
        }
        let (idx_lo, _) = self.bounds(idx);
        idx_lo.is_some_and(|l| l >= lo) && self.proves_lt(idx, hi_exclusive)
    }

    /// Whether the octagon proves $lo \le idx \le hi$.
    pub(super) fn proves_in_const_range(
        &mut self,
        idx: OctVar,
        lo: i64,
        hi_inclusive: i64,
    ) -> bool {
        self.close();
        if self.bottom {
            return true;
        }
        let (idx_lo, idx_hi) = self.bounds(idx);
        idx_lo.is_some_and(|l| l >= lo) && idx_hi.is_some_and(|h| h <= hi_inclusive)
    }

    /// Whether the octagon proves $v \ne 0$ (either $v \ge 1$ or $v \le -1$).
    pub(super) fn proves_nonzero(&mut self, var: OctVar) -> bool {
        self.close();
        if self.bottom {
            return true;
        }
        let (lo, hi) = self.bounds(var);
        lo.is_some_and(|l| l >= 1) || hi.is_some_and(|h| h <= -1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relational_loop_and_offset_bounds() {
        let mut oct = Octagon::new();
        let n = OctVar::Count(0);
        let idx = OctVar::LoopIndex(0);
        let prev = OctVar::Value(ValueId(10));

        oct.add_ge(n, 0);
        oct.add_ge(idx, 0);
        oct.add_diff_le(idx, n, -1); // idx < n

        assert!(oct.proves_in_range(idx, 0, n));
        assert_eq!(oct.bounds(n).0, Some(1), "0 <= idx < n implies n >= 1");

        // Branch `if idx > 0 { let prev = idx - 1; ... }`
        let mut branch = oct.clone();
        branch.add_ge(idx, 1);
        branch.set_eq_offset(prev, idx, -1);
        assert!(branch.proves_in_range(prev, 0, n));
        assert!(branch.proves_diff_le(prev, n, -2));
    }

    #[test]
    fn unsatisfiable_and_forget_and_join() {
        let mut a = Octagon::new();
        let x = OctVar::Value(ValueId(1));
        let y = OctVar::Value(ValueId(2));
        let z = OctVar::Value(ValueId(3));

        a.add_ge(x, 0);
        a.add_diff_le(x, y, -1); // x < y
        a.add_diff_le(y, z, -1); // y < z
        a.forget(y);
        assert!(
            a.proves_diff_le(x, z, -2),
            "transitive x <= z - 2 survives forget(y)"
        );

        let mut dead = a.clone();
        dead.add_le(x, -1);
        assert!(dead.is_bottom());

        let mut b = Octagon::new();
        b.add_ge(x, 5);
        b.add_le(x, 10);
        let mut a2 = Octagon::new();
        a2.add_ge(x, 1);
        a2.add_le(x, 3);
        let mut merged = a2.join(&mut b);
        assert_eq!(merged.bounds(x), (Some(1), Some(10)));
        assert!(merged.proves_nonzero(x));
    }

    /// Reference dense O(d^3) strong closure used purely to verify that the
    /// sparse incremental closure matches cell-for-cell on random sequences.
    fn full_close_reference(mut m: Vec<i64>, d: usize) -> (bool, Vec<i64>) {
        for k in 0..d {
            for i in 0..d {
                let mik = m[i * d + k];
                if mik >= OCT_INF {
                    continue;
                }
                for j in 0..d {
                    let mkj = m[k * d + j];
                    if mkj >= OCT_INF {
                        continue;
                    }
                    let cand = sat_add(mik, mkj);
                    if cand < m[i * d + j] {
                        m[i * d + j] = cand;
                    }
                }
            }
        }
        for i in 0..d {
            if m[i * d + i] < 0 {
                return (true, m);
            }
            let opp = i ^ 1;
            if m[opp * d + i] < OCT_INF {
                let even = div_floor_2(m[opp * d + i]).saturating_mul(2);
                if even < m[opp * d + i] {
                    m[opp * d + i] = even;
                }
            }
        }
        for i in 0..d {
            let u_i = m[i * d + (i ^ 1)];
            if u_i >= OCT_INF {
                continue;
            }
            for j in 0..d {
                let u_j = m[(j ^ 1) * d + j];
                if u_j >= OCT_INF {
                    continue;
                }
                let sum = sat_add(u_i, u_j);
                if sum < OCT_INF {
                    let strong = div_floor_2(sum);
                    if strong < m[i * d + j] {
                        m[i * d + j] = strong;
                    }
                }
            }
            if m[i * d + i] < 0 {
                return (true, m);
            }
        }
        (false, m)
    }

    #[test]
    fn incremental_close_matches_full_floyd_warshall() {
        let mut seed: u64 = 0x517cc1b727220a95;
        let mut next = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed >> 16
        };

        for _case in 0..80 {
            let mut inc = Octagon::new();
            let mut batch = Octagon::new();
            let vars: Vec<OctVar> = (0..8).map(|i| OctVar::Value(ValueId(i))).collect();
            for step in 0..24 {
                let kind = next() % 5;
                let a = vars[(next() as usize) % vars.len()];
                let b = vars[(next() as usize) % vars.len()];
                let c = ((next() % 25) as i64) - 8;
                match kind {
                    0 => {
                        inc.add_le(a, c);
                        batch.add_le(a, c);
                    }
                    1 => {
                        inc.add_ge(a, c);
                        batch.add_ge(a, c);
                    }
                    2 => {
                        inc.add_diff_le(a, b, c);
                        batch.add_diff_le(a, b, c);
                    }
                    3 => {
                        inc.add_sum_le(a, b, c);
                        batch.add_sum_le(a, b, c);
                    }
                    _ => {
                        inc.add_sum_ge(a, b, c);
                        batch.add_sum_ge(a, b, c);
                    }
                }
                // Interleave frequent incremental closes on `inc` while checking
                // against a fresh dense full reference closure on `batch`.
                if step % 2 == 0 || inc.bottom {
                    inc.close();
                    let (ref_bottom, ref_m) = if batch.bottom {
                        (true, batch.m.clone())
                    } else {
                        full_close_reference(batch.m.clone(), batch.dim())
                    };
                    assert_eq!(inc.bottom, ref_bottom, "bottom mismatch at step {step}");
                    if !ref_bottom {
                        assert_eq!(inc.m, ref_m, "matrix mismatch at step {step}");
                    } else {
                        break;
                    }
                }
            }
        }
    }
}
