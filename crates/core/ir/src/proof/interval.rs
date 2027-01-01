//! Abstract interval domain (`Interval`, `AbsBool`, `AbsScalar`, `AbsVal`).

/// Sound floating-point interval enclosure `[lo, hi]` with explicit NaN/Inf
/// tracking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    /// Guaranteed lower bound (when finite).
    pub lo: f64,
    /// Guaranteed upper bound (when finite).
    pub hi: f64,
    /// Whether this expression may evaluate to NaN.
    pub may_be_nan: bool,
    /// Whether this expression may evaluate to `+Inf` or `-Inf`.
    pub may_be_inf: bool,
}

/// Conservative finite envelope for unconstrained `f32`/`f64` variables when
/// the user provides no tighter range assumption (still permits 0 and negative
/// values so div-zero / sqrt-neg proofs remain strictly sound!).
const UNCONSTRAINED_FINITE: f64 = 1.0e18;

impl Interval {
    /// Exact constant interval `[x, x]`.
    pub fn point(x: f64) -> Self {
        if x.is_nan() {
            Self::top()
        } else if !x.is_finite() {
            Self {
                lo: x,
                hi: x,
                may_be_nan: false,
                may_be_inf: true,
            }
        } else {
            Self {
                lo: x,
                hi: x,
                may_be_nan: false,
                may_be_inf: false,
            }
        }
    }

    /// Finite closed interval `[lo, hi]`.
    pub fn range(lo: f64, hi: f64) -> Self {
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        if lo.is_nan() || hi.is_nan() {
            Self::top()
        } else {
            Self {
                lo,
                hi,
                may_be_nan: false,
                may_be_inf: !lo.is_finite() || !hi.is_finite(),
            }
        }
    }

    /// Any unconstrained finite number (`[-1e18, 1e18]`, includes `0` and
    /// negative numbers).
    pub fn any_finite() -> Self {
        Self::range(-UNCONSTRAINED_FINITE, UNCONSTRAINED_FINITE)
    }

    /// Exact 32-bit signed integer range (`[i32::MIN, i32::MAX]`).
    pub fn i32_range() -> Self {
        Self::range(f64::from(i32::MIN), f64::from(i32::MAX))
    }

    /// Exact 64-bit signed integer range (`[i64::MIN, i64::MAX]`, finite in f64/f32).
    pub fn i64_range() -> Self {
        Self::range(i64::MIN as f64, i64::MAX as f64)
    }

    /// Intersects a checked 32-bit signed integer interval with `[i32::MIN, i32::MAX]`.
    /// Checked integer `Add`/`Sub`/`Mul` trap on overflow rather than wrapping,
    /// so every non-trapping result lies inside `[lo.max(MIN), hi.min(MAX)]`.
    pub(super) fn clamp_i32(self) -> Self {
        if self.may_be_nan {
            return Self::i32_range();
        }
        let lo = self.eff_lo().max(f64::from(i32::MIN));
        let hi = self.eff_hi().min(f64::from(i32::MAX));
        if lo <= hi {
            Self::range(lo, hi)
        } else {
            Self::i32_range()
        }
    }

    /// Intersects a checked 64-bit signed integer interval with `[i64::MIN, i64::MAX]`.
    pub(super) fn clamp_i64(self) -> Self {
        if self.may_be_nan {
            return Self::i64_range();
        }
        let lo = self.eff_lo().max(i64::MIN as f64);
        let hi = self.eff_hi().min(i64::MAX as f64);
        if lo <= hi {
            Self::range(lo, hi)
        } else {
            Self::i64_range()
        }
    }

    /// Any non-negative finite number (`[0, 1e18]`, e.g. `coord`, `element`).
    pub fn non_negative() -> Self {
        Self::range(0.0, UNCONSTRAINED_FINITE)
    }

    /// Strictly positive domain extent (`[1, 1e18]`): a kernel invocation only
    /// runs when every axis of its execution domain has at least one element.
    pub fn positive_extent() -> Self {
        Self::range(1.0, UNCONSTRAINED_FINITE)
    }

    /// Top element: completely unknown (may be NaN or Inf).
    pub fn top() -> Self {
        Self {
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            may_be_nan: true,
            may_be_inf: true,
        }
    }

    /// Whether this interval is guaranteed strictly finite (never NaN or Inf).
    pub fn is_finite(&self) -> bool {
        !self.may_be_nan && !self.may_be_inf && self.lo.is_finite() && self.hi.is_finite()
    }

    /// Whether `0.0` lies inside `[lo, hi]` (or the interval may be NaN).
    pub fn contains_zero(&self) -> bool {
        self.may_be_nan || (self.lo <= 0.0 && self.hi >= 0.0)
    }

    /// Interval join (convex hull) across control-flow branches.
    pub fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
            may_be_nan: self.may_be_nan || other.may_be_nan,
            may_be_inf: self.may_be_inf || other.may_be_inf,
        }
    }

    /// Interval intersection (refinement under a branch guard).
    pub fn intersect(self, other: Self) -> Self {
        let lo = self.eff_lo().max(other.eff_lo());
        let hi = self.eff_hi().min(other.eff_hi());
        if lo > hi {
            // Unreachable branch: keep narrowest valid point.
            Self {
                lo: self.lo,
                hi: self.hi,
                may_be_nan: false,
                may_be_inf: false,
            }
        } else {
            Self {
                lo,
                hi,
                may_be_nan: self.may_be_nan && other.may_be_nan,
                may_be_inf: Self::exceeds_f32(lo) || Self::exceeds_f32(hi),
            }
        }
    }

    pub(super) fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
            may_be_nan: self.may_be_nan,
            may_be_inf: self.may_be_inf,
        }
    }

    pub(super) fn may_be_neg_inf(self) -> bool {
        self.lo == f64::NEG_INFINITY || (self.may_be_inf && self.lo < -(f32::MAX as f64))
    }

    pub(super) fn may_be_pos_inf(self) -> bool {
        self.hi == f64::INFINITY || (self.may_be_inf && self.hi > f32::MAX as f64)
    }

    pub(super) fn add(self, other: Self) -> Self {
        if self.may_be_nan || other.may_be_nan {
            return Self::top();
        }
        if self.may_be_inf || other.may_be_inf {
            let a_neg = self.may_be_neg_inf();
            let a_pos = self.may_be_pos_inf();
            let b_neg = other.may_be_neg_inf();
            let b_pos = other.may_be_pos_inf();
            if (a_neg && b_pos) || (a_pos && b_neg) {
                return Self::top();
            }
            let lo = if a_neg || b_neg {
                f64::NEG_INFINITY
            } else {
                self.lo + other.lo
            };
            let hi = if a_pos || b_pos {
                f64::INFINITY
            } else {
                self.hi + other.hi
            };
            return Self {
                lo,
                hi,
                may_be_nan: false,
                may_be_inf: true,
            };
        }
        let lo = self.lo + other.lo;
        let hi = self.hi + other.hi;
        let inf = !lo.is_finite()
            || !hi.is_finite()
            || lo.abs() > f32::MAX as f64
            || hi.abs() > f32::MAX as f64;
        Self {
            lo,
            hi,
            may_be_nan: false,
            may_be_inf: inf,
        }
    }

    pub(super) fn sub(self, other: Self) -> Self {
        self.add(other.neg())
    }

    pub(super) fn mul(self, other: Self) -> Self {
        if self.may_be_nan || other.may_be_nan {
            return Self::top();
        }
        if self.may_be_inf || other.may_be_inf {
            // `0 * inf` produces NaN in IEEE-754.
            if (self.may_be_inf && other.contains_zero())
                || (other.may_be_inf && self.contains_zero())
            {
                return Self::top();
            }
            let a_lo = if self.may_be_neg_inf() {
                f64::NEG_INFINITY
            } else {
                self.lo
            };
            let a_hi = if self.may_be_pos_inf() {
                f64::INFINITY
            } else {
                self.hi
            };
            let b_lo = if other.may_be_neg_inf() {
                f64::NEG_INFINITY
            } else {
                other.lo
            };
            let b_hi = if other.may_be_pos_inf() {
                f64::INFINITY
            } else {
                other.hi
            };
            let p1 = a_lo * b_lo;
            let p2 = a_lo * b_hi;
            let p3 = a_hi * b_lo;
            let p4 = a_hi * b_hi;
            if p1.is_nan() || p2.is_nan() || p3.is_nan() || p4.is_nan() {
                return Self::top();
            }
            return Self {
                lo: p1.min(p2).min(p3).min(p4),
                hi: p1.max(p2).max(p3).max(p4),
                may_be_nan: false,
                may_be_inf: true,
            };
        }
        let p1 = self.lo * other.lo;
        let p2 = self.lo * other.hi;
        let p3 = self.hi * other.lo;
        let p4 = self.hi * other.hi;
        let lo = p1.min(p2).min(p3).min(p4);
        let hi = p1.max(p2).max(p3).max(p4);
        let inf = !lo.is_finite()
            || !hi.is_finite()
            || lo.abs() > f32::MAX as f64
            || hi.abs() > f32::MAX as f64;
        Self {
            lo,
            hi,
            may_be_nan: false,
            may_be_inf: inf,
        }
    }

    pub(super) fn square(self) -> Self {
        if self.may_be_nan {
            return Self::top();
        }
        if self.may_be_inf {
            let eff_lo = self.eff_lo();
            let eff_hi = self.eff_hi();
            let lo = if eff_lo <= 0.0 && eff_hi >= 0.0 {
                0.0
            } else {
                let m = eff_lo.abs().min(eff_hi.abs());
                let sq = m * m;
                if sq.is_finite() { sq } else { f32::MAX as f64 }
            };
            return Self {
                lo,
                hi: f64::INFINITY,
                may_be_nan: false,
                may_be_inf: true,
            };
        }
        let a = self.lo.abs();
        let b = self.hi.abs();
        let lo = if self.lo <= 0.0 && self.hi >= 0.0 {
            0.0
        } else {
            let m = a.min(b);
            m * m
        };
        let m_hi = a.max(b);
        let hi = m_hi * m_hi;
        let inf = !hi.is_finite() || hi > f32::MAX as f64;
        Self {
            lo,
            hi,
            may_be_nan: false,
            may_be_inf: inf,
        }
    }

    pub(super) fn div(self, other: Self) -> (Self, bool) {
        if other.contains_zero() {
            return (Self::top(), false);
        }
        if self.may_be_nan || other.may_be_nan {
            return (Self::top(), true);
        }
        let (r_lo, r_hi) = if other.may_be_inf {
            if self.may_be_inf {
                // `±Inf / ±Inf` produces NaN in IEEE-754.
                return (Self::top(), true);
            }
            if other.lo > 0.0 {
                (0.0, 1.0 / other.lo)
            } else {
                (1.0 / other.hi, 0.0)
            }
        } else {
            (1.0 / other.hi, 1.0 / other.lo)
        };
        if !r_lo.is_finite() || !r_hi.is_finite() {
            return (Self::top(), true);
        }
        let recip = Self {
            lo: r_lo,
            hi: r_hi,
            may_be_nan: false,
            may_be_inf: Self::exceeds_f32(r_lo) || Self::exceeds_f32(r_hi),
        };
        (self.mul(recip), true)
    }

    pub(super) fn eff_lo(self) -> f64 {
        if self.may_be_neg_inf() {
            f64::NEG_INFINITY
        } else {
            self.lo
        }
    }

    pub(super) fn eff_hi(self) -> f64 {
        if self.may_be_pos_inf() {
            f64::INFINITY
        } else {
            self.hi
        }
    }

    pub(super) fn exceeds_f32(x: f64) -> bool {
        !x.is_finite() || x.abs() > f32::MAX as f64
    }

    pub(super) fn abs(self) -> Self {
        if self.may_be_nan {
            return Self::top();
        }
        let lo = if self.lo <= 0.0 && self.hi >= 0.0 {
            0.0
        } else {
            self.lo.abs().min(self.hi.abs())
        };
        let hi = if self.may_be_neg_inf() || self.may_be_pos_inf() {
            f64::INFINITY
        } else {
            self.lo.abs().max(self.hi.abs())
        };
        Self {
            lo,
            hi,
            may_be_nan: false,
            may_be_inf: self.may_be_inf || Self::exceeds_f32(lo) || Self::exceeds_f32(hi),
        }
    }

    pub(super) fn min(self, other: Self) -> Self {
        if self.may_be_nan || other.may_be_nan {
            return Self::top();
        }
        let lo = self.eff_lo().min(other.eff_lo());
        let hi = self.eff_hi().min(other.eff_hi());
        Self {
            lo,
            hi,
            may_be_nan: false,
            may_be_inf: Self::exceeds_f32(lo) || Self::exceeds_f32(hi),
        }
    }

    pub(super) fn max(self, other: Self) -> Self {
        if self.may_be_nan || other.may_be_nan {
            return Self::top();
        }
        let lo = self.eff_lo().max(other.eff_lo());
        let hi = self.eff_hi().max(other.eff_hi());
        Self {
            lo,
            hi,
            may_be_nan: false,
            may_be_inf: Self::exceeds_f32(lo) || Self::exceeds_f32(hi),
        }
    }
}
// ── Path-Sensitive Interval Abstract Interpreter ─────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AbsBool {
    AlwaysTrue,
    AlwaysFalse,
    Unknown,
}

impl AbsBool {
    pub(super) fn not(self) -> Self {
        match self {
            Self::AlwaysTrue => Self::AlwaysFalse,
            Self::AlwaysFalse => Self::AlwaysTrue,
            Self::Unknown => Self::Unknown,
        }
    }
    pub(super) fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::AlwaysFalse, _) | (_, Self::AlwaysFalse) => Self::AlwaysFalse,
            (Self::AlwaysTrue, Self::AlwaysTrue) => Self::AlwaysTrue,
            _ => Self::Unknown,
        }
    }
    pub(super) fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::AlwaysTrue, _) | (_, Self::AlwaysTrue) => Self::AlwaysTrue,
            (Self::AlwaysFalse, Self::AlwaysFalse) => Self::AlwaysFalse,
            _ => Self::Unknown,
        }
    }
}

/// Abstract scalar value pairing a closed interval with a non-zero / minimum-magnitude
/// fact (`|v| >= min_abs`) so guards like `abs(d) > eps` or `d != 0` stay sound even
/// when the interval hull spans both negative and positive values.
#[derive(Clone, Copy, Debug)]
pub(super) struct AbsScalar {
    pub(super) iv: Interval,
    pub(super) nonzero: bool,
    pub(super) min_abs: f64,
}

impl AbsScalar {
    pub(super) fn from_interval(iv: Interval) -> Self {
        let min_abs = if iv.may_be_nan {
            0.0
        } else if iv.lo > 0.0 {
            iv.lo
        } else if iv.hi < 0.0 {
            -iv.hi
        } else {
            0.0
        };
        Self {
            iv,
            nonzero: min_abs > 0.0,
            min_abs,
        }
    }

    pub(super) fn join(self, other: Self) -> Self {
        let iv = self.iv.join(other.iv);
        let base = Self::from_interval(iv);
        if iv.may_be_nan {
            return base;
        }
        let nonzero = base.nonzero || (self.nonzero && other.nonzero);
        let min_abs = base.min_abs.max(self.min_abs.min(other.min_abs));
        Self {
            iv,
            nonzero,
            min_abs,
        }
    }

    pub(super) fn with_min_abs(self, bound: f64) -> Self {
        if self.iv.may_be_nan || !bound.is_finite() || bound <= 0.0 {
            return self;
        }
        let iv = if self.iv.lo >= 0.0 {
            self.iv.intersect(Interval::range(bound, f64::INFINITY))
        } else if self.iv.hi <= 0.0 {
            self.iv
                .intersect(Interval::range(f64::NEG_INFINITY, -bound))
        } else {
            self.iv
        };
        let mut out = Self::from_interval(iv);
        out.nonzero = true;
        out.min_abs = out.min_abs.max(self.min_abs).max(bound);
        out
    }

    pub(super) fn with_nonzero(self, is_int: bool) -> Self {
        if self.iv.may_be_nan {
            return self;
        }
        if is_int {
            return self.with_min_abs(1.0);
        }
        Self {
            iv: self.iv,
            nonzero: true,
            min_abs: self.min_abs,
        }
    }

    pub(super) fn neg(self) -> Self {
        Self {
            iv: self.iv.neg(),
            nonzero: self.nonzero,
            min_abs: self.min_abs,
        }
    }

    pub(super) fn abs(self) -> Self {
        let mut iv = self.iv.abs();
        if !iv.may_be_nan && self.min_abs > 0.0 {
            iv.lo = iv.lo.max(self.min_abs);
            if iv.lo > iv.hi {
                iv.hi = iv.lo;
            }
        }
        let mut out = Self::from_interval(iv);
        if !iv.may_be_nan && self.nonzero {
            out.nonzero = true;
            out.min_abs = out.min_abs.max(self.min_abs);
        }
        out
    }

    pub(super) fn square(self) -> Self {
        let mut iv = self.iv.square();
        if !iv.may_be_nan && self.min_abs > 0.0 {
            let sq_min = self.min_abs * self.min_abs;
            if sq_min.is_finite() {
                iv.lo = iv.lo.max(sq_min);
                if iv.lo > iv.hi {
                    iv.hi = iv.lo;
                }
            }
        }
        let mut out = Self::from_interval(iv);
        if !iv.may_be_nan && self.nonzero {
            out.nonzero = true;
            out.min_abs = out.min_abs.max(self.min_abs * self.min_abs);
        }
        out
    }

    pub(super) fn mul(self, other: Self) -> Self {
        let iv = self.iv.mul(other.iv);
        let mut out = Self::from_interval(iv);
        if !iv.may_be_nan && self.nonzero && other.nonzero {
            out.nonzero = true;
            let prod = self.min_abs * other.min_abs;
            if prod.is_finite() {
                out.min_abs = out.min_abs.max(prod);
            }
        }
        out
    }

    pub(super) fn div(self, other: Self) -> (Self, bool) {
        if !other.iv.contains_zero() {
            let (q, safe) = self.iv.div(other.iv);
            return (Self::from_interval(q), safe);
        }
        if !other.iv.may_be_nan && other.min_abs > 0.0 {
            let r_bound = 1.0 / other.min_abs;
            let recip = if other.iv.lo >= 0.0 {
                Interval::range(0.0, r_bound)
            } else if other.iv.hi <= 0.0 {
                Interval::range(-r_bound, 0.0)
            } else {
                Interval::range(-r_bound, r_bound)
            };
            if !r_bound.is_finite() || r_bound > f32::MAX as f64 {
                let (lo, hi) = if !self.iv.may_be_nan && self.iv.lo >= 0.0 && other.iv.lo >= 0.0
                    || !self.iv.may_be_nan && self.iv.hi <= 0.0 && other.iv.hi <= 0.0
                {
                    (0.0, f64::INFINITY)
                } else if !self.iv.may_be_nan && self.iv.lo >= 0.0 && other.iv.hi <= 0.0
                    || !self.iv.may_be_nan && self.iv.hi <= 0.0 && other.iv.lo >= 0.0
                {
                    (f64::NEG_INFINITY, 0.0)
                } else {
                    (f64::NEG_INFINITY, f64::INFINITY)
                };
                return (
                    Self::from_interval(Interval {
                        lo,
                        hi,
                        may_be_nan: self.iv.may_be_nan
                            || (self.iv.may_be_inf && other.iv.may_be_inf),
                        may_be_inf: true,
                    }),
                    true,
                );
            }
            return (Self::from_interval(self.iv.mul(recip)), true);
        }
        if !other.iv.may_be_nan && other.nonzero {
            let (lo, hi) = if !self.iv.may_be_nan && self.iv.lo >= 0.0 && other.iv.lo >= 0.0
                || !self.iv.may_be_nan && self.iv.hi <= 0.0 && other.iv.hi <= 0.0
            {
                (0.0, f64::INFINITY)
            } else if !self.iv.may_be_nan && self.iv.lo >= 0.0 && other.iv.hi <= 0.0
                || !self.iv.may_be_nan && self.iv.hi <= 0.0 && other.iv.lo >= 0.0
            {
                (f64::NEG_INFINITY, 0.0)
            } else {
                (f64::NEG_INFINITY, f64::INFINITY)
            };
            return (
                Self::from_interval(Interval {
                    lo,
                    hi,
                    may_be_nan: self.iv.may_be_nan || (self.iv.may_be_inf && other.iv.may_be_inf),
                    may_be_inf: true,
                }),
                true,
            );
        }
        (Self::from_interval(Interval::top()), false)
    }
}

#[derive(Clone, Debug)]
pub(super) enum AbsVal {
    Scalar(AbsScalar),
    Bool(AbsBool),
    Aggregate(Vec<AbsVal>),
}

impl AbsVal {
    pub(super) fn scalar(iv: Interval) -> Self {
        Self::Scalar(AbsScalar::from_interval(iv))
    }

    pub(super) fn as_scalar(&self) -> AbsScalar {
        match self {
            Self::Scalar(s) => *s,
            Self::Bool(AbsBool::AlwaysTrue) => AbsScalar::from_interval(Interval::point(1.0)),
            Self::Bool(AbsBool::AlwaysFalse) => AbsScalar::from_interval(Interval::point(0.0)),
            Self::Bool(AbsBool::Unknown) => AbsScalar::from_interval(Interval::range(0.0, 1.0)),
            Self::Aggregate(_) => AbsScalar::from_interval(Interval::top()),
        }
    }

    pub(super) fn as_interval(&self) -> Interval {
        self.as_scalar().iv
    }

    pub(super) fn as_bool(&self) -> AbsBool {
        match self {
            Self::Bool(b) => *b,
            _ => AbsBool::Unknown,
        }
    }

    pub(super) fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Scalar(a), Self::Scalar(b)) => Self::Scalar(a.join(*b)),
            (Self::Bool(a), Self::Bool(b)) => {
                if a == b {
                    Self::Bool(*a)
                } else {
                    Self::Bool(AbsBool::Unknown)
                }
            }
            (Self::Aggregate(xs), Self::Aggregate(ys)) if xs.len() == ys.len() => {
                Self::Aggregate(xs.iter().zip(ys).map(|(x, y)| x.join(y)).collect())
            }
            _ => Self::scalar(Interval::top()),
        }
    }

    pub(super) fn flatten_intervals(&self) -> Vec<Interval> {
        let mut out = Vec::new();
        self.push_intervals(&mut out);
        out
    }

    fn push_intervals(&self, out: &mut Vec<Interval>) {
        match self {
            Self::Scalar(s) => out.push(s.iv),
            Self::Bool(_) => out.push(self.as_interval()),
            Self::Aggregate(xs) => {
                for x in xs {
                    x.push_intervals(out);
                }
            }
        }
    }

    pub(super) fn extract(&self, idx: usize) -> Self {
        match self {
            Self::Aggregate(xs) => xs
                .get(idx)
                .cloned()
                .unwrap_or_else(|| Self::scalar(Interval::top())),
            other => other.clone(),
        }
    }

    pub(super) fn map_scalars(&self, f: &mut impl FnMut(Interval) -> Interval) -> Self {
        match self {
            Self::Scalar(s) => Self::scalar(f(s.iv)),
            Self::Bool(_) => self.clone(),
            Self::Aggregate(xs) => Self::Aggregate(xs.iter().map(|x| x.map_scalars(f)).collect()),
        }
    }

    pub(super) fn map_abs(&self, f: &mut impl FnMut(AbsScalar) -> AbsScalar) -> Self {
        match self {
            Self::Scalar(s) => Self::Scalar(f(*s)),
            Self::Bool(_) => self.clone(),
            Self::Aggregate(xs) => Self::Aggregate(xs.iter().map(|x| x.map_abs(f)).collect()),
        }
    }

    pub(super) fn zip_scalars(
        &self,
        other: &Self,
        f: &mut impl FnMut(Interval, Interval) -> Interval,
    ) -> Self {
        match (self, other) {
            (Self::Scalar(a), Self::Scalar(b)) => Self::scalar(f(a.iv, b.iv)),
            (Self::Aggregate(xs), Self::Aggregate(ys)) if xs.len() == ys.len() => Self::Aggregate(
                xs.iter()
                    .zip(ys)
                    .map(|(x, y)| x.zip_scalars(y, f))
                    .collect(),
            ),
            (Self::Aggregate(xs), Self::Scalar(b)) => Self::Aggregate(
                xs.iter()
                    .map(|x| x.zip_scalars(&Self::Scalar(*b), f))
                    .collect(),
            ),
            (Self::Scalar(a), Self::Aggregate(ys)) => Self::Aggregate(
                ys.iter()
                    .map(|y| Self::Scalar(*a).zip_scalars(y, f))
                    .collect(),
            ),
            _ => Self::scalar(Interval::top()),
        }
    }

    pub(super) fn zip_abs(
        &self,
        other: &Self,
        f: &mut impl FnMut(AbsScalar, AbsScalar) -> AbsScalar,
    ) -> Self {
        match (self, other) {
            (Self::Scalar(a), Self::Scalar(b)) => Self::Scalar(f(*a, *b)),
            (Self::Aggregate(xs), Self::Aggregate(ys)) if xs.len() == ys.len() => {
                Self::Aggregate(xs.iter().zip(ys).map(|(x, y)| x.zip_abs(y, f)).collect())
            }
            (Self::Aggregate(xs), Self::Scalar(b)) => {
                Self::Aggregate(xs.iter().map(|x| x.zip_abs(&Self::Scalar(*b), f)).collect())
            }
            (Self::Scalar(a), Self::Aggregate(ys)) => {
                Self::Aggregate(ys.iter().map(|y| Self::Scalar(*a).zip_abs(y, f)).collect())
            }
            _ => Self::scalar(Interval::top()),
        }
    }
}
