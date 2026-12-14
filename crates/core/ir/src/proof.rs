//! Proof-Carrying Laws: compile-time static abstract interpretation and
//! E-Graph symbolic conservation law verification over Entelechy IR (L3).
//!
//! Before a Kernel executes a single frame, [`prove_module`] derives machine-
//! checkable mathematical certificates:
//! - **Division-by-zero freedom** (`no_div_zero`), with path-sensitive `if`
//!   branch condition refinement (e.g. `if denom > 0.001 { 1.0 / denom }`).
//! - **Finiteness** (`finite_output`): proves no `0/0`, `sqrt(<0)`, `log(<=0)`,
//!   `asin`/`acos` outside `[-1, 1]`, or floating-point overflow to infinity.
//! - **Tight output interval bounds** (`output_bounds`): guaranteed `[lo, hi]`
//!   range per output scalar, automatically leveraging typed Field storage
//!   encodings (`unorm8`/`unorm16` in `[0, 1]`, `snorm8` in `[-1, 1]`).
//! - **Reduction laws** (`reduce_laws`): proves commutativity and associativity
//!   of `Mode::Reduce` `merge` functions.
//! - **Symbolic conservation & inequality invariants** (`invariants`): proves
//!   laws like `out.alice + out.bob == in.alice + in.bob` (currency/mass
//!   conservation), `out.p1 + out.p2 == in.p1 + in.p2` (momentum conservation),
//!   or `out >= 0.0` for all possible real inputs via E-Graph equality
//!   saturation + interval arithmetic, or emits concrete counterexamples when
//!   violated.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::egraph::{
    ConstVal, EGraph, ENode, Id, ProofVerdict, ReduceLawsProof, RewriteMode, SaturateLimits,
    lift_function, probe_disagreement, prove_reduce_laws, saturate_until,
};
use crate::{
    BinaryOp, Block, Encoding, Function, Instruction, Intrinsic, IrHash, KernelId, Module, Op,
    StructDef, Type, UnaryOp, Validated, Value, ValueId, number_names,
};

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
    fn clamp_i32(self) -> Self {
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
    fn clamp_i64(self) -> Self {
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

    fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
            may_be_nan: self.may_be_nan,
            may_be_inf: self.may_be_inf,
        }
    }

    fn may_be_neg_inf(self) -> bool {
        self.lo == f64::NEG_INFINITY || (self.may_be_inf && self.lo < -(f32::MAX as f64))
    }

    fn may_be_pos_inf(self) -> bool {
        self.hi == f64::INFINITY || (self.may_be_inf && self.hi > f32::MAX as f64)
    }

    fn add(self, other: Self) -> Self {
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

    fn sub(self, other: Self) -> Self {
        self.add(other.neg())
    }

    fn mul(self, other: Self) -> Self {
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

    fn square(self) -> Self {
        if self.may_be_nan || self.may_be_inf {
            return Self::top();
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

    fn div(self, other: Self) -> (Self, bool) {
        if other.contains_zero() {
            return (Self::top(), false);
        }
        if self.may_be_nan || other.may_be_nan || other.may_be_inf {
            return (Self::top(), true);
        }
        let r_lo = 1.0 / other.hi;
        let r_hi = 1.0 / other.lo;
        if !r_lo.is_finite() || !r_hi.is_finite() {
            return (Self::top(), true);
        }
        let recip = Interval::range(r_lo, r_hi);
        (self.mul(recip), true)
    }

    fn eff_lo(self) -> f64 {
        if self.may_be_neg_inf() {
            f64::NEG_INFINITY
        } else {
            self.lo
        }
    }

    fn eff_hi(self) -> f64 {
        if self.may_be_pos_inf() {
            f64::INFINITY
        } else {
            self.hi
        }
    }

    fn exceeds_f32(x: f64) -> bool {
        !x.is_finite() || x.abs() > f32::MAX as f64
    }

    fn abs(self) -> Self {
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

    fn min(self, other: Self) -> Self {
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

    fn max(self, other: Self) -> Self {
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

/// Optional input/parameter range assumptions supplied to [`prove_module`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProofAssumptions {
    /// Range `[min, max]` for named parameters or inputs (e.g. `"mass"` ->
    /// `(0.1, 100.0)` or `"src.x"` -> `(0.0, 1.0)`).
    pub ranges: BTreeMap<String, (f64, f64)>,
}

/// Proven range for one scalar channel of a Kernel output.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarBound {
    /// Logical scalar name (`""` for plain scalar, `"x"`/`"r"`/`"pos.x"` for
    /// vectors and structs).
    pub name: String,
    /// Proven interval enclosure.
    pub interval: Interval,
}

/// Proven bounds for one manifest output port.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputBound {
    /// Output port name.
    pub port: String,
    /// Per-scalar interval bounds in schema order.
    pub scalars: Vec<ScalarBound>,
    /// Whether every scalar of this output is proven strictly finite.
    pub finite: bool,
}

/// Proof outcome for one user-declared conservation or inequality invariant.
#[derive(Clone, Debug, PartialEq)]
pub struct InvariantProof {
    /// Original invariant expression text.
    pub expression: String,
    /// Proof verdict (`Proved`, `Disproved` with counterexample, or `Unknown`).
    pub verdict: ProofVerdict,
}

/// Machine-checkable compile-time proof certificate for one Kernel module.
#[derive(Clone, Debug, PartialEq)]
pub struct ProofCertificate {
    /// Kernel id proved.
    pub kernel: KernelId,
    /// Content-addressed semantic [`IrHash`] of the proved IR.
    pub semantic_hash: IrHash,
    /// Whether every division/remainder site is proven division-by-zero-free.
    pub no_div_zero: ProofVerdict,
    /// Number of division/remainder operations statically checked.
    pub div_sites_checked: usize,
    /// Whether every output scalar is proven strictly finite (no NaN or Inf).
    pub finite_output: ProofVerdict,
    /// Tightest proven interval bounds per output port and scalar.
    pub output_bounds: Vec<OutputBound>,
    /// Commutativity and associativity proof for `Mode::Reduce` Kernels.
    pub reduce_laws: Option<ReduceLawsProof>,
    /// Proofs of user-supplied conservation and inequality invariants.
    pub invariants: Vec<InvariantProof>,
}

/// Runs compile-time static proof-carrying analysis and symbolic invariant
/// verification on `module`.
pub fn prove_module(
    module: &Validated,
    assumptions: &ProofAssumptions,
    invariants: &[String],
    limits: SaturateLimits,
) -> ProofCertificate {
    let semantic_hash = module.semantic_hash();
    let opt = crate::optimize((**module).clone());

    // 1. Path-sensitive interval abstract interpretation over `entry`.
    let mut interp = IntervalInterp::new(&opt, assumptions);
    let results = interp.eval_function(&opt.entry, &[]);

    let mut output_bounds = Vec::with_capacity(opt.manifest.outputs.len());
    let mut all_finite = true;
    let mut non_finite_reasons = Vec::new();

    for (port, abs) in opt.manifest.outputs.iter().zip(&results) {
        let names =
            number_names(port.ty.element, &opt.structs).unwrap_or_else(|| vec![String::new()]);
        let intervals = abs.flatten_intervals();
        let mut scalars = Vec::with_capacity(intervals.len());
        let mut port_finite = true;
        for (i, iv) in intervals.into_iter().enumerate() {
            let name = names.get(i).cloned().unwrap_or_else(|| i.to_string());
            if !iv.is_finite() {
                port_finite = false;
                all_finite = false;
                let ch = if name.is_empty() {
                    port.name.clone()
                } else {
                    format!("{}.{name}", port.name)
                };
                non_finite_reasons.push(format!(
                    "`{ch}` interval [{}, {}] (nan={}, inf={})",
                    iv.lo, iv.hi, iv.may_be_nan, iv.may_be_inf
                ));
            }
            scalars.push(ScalarBound { name, interval: iv });
        }
        output_bounds.push(OutputBound {
            port: port.name.clone(),
            scalars,
            finite: port_finite,
        });
    }

    let no_div_zero = if interp.div_zero_risks.is_empty() {
        ProofVerdict::Proved {
            rules_used: vec!["interval_path_sensitive_div_check".to_owned()],
            iterations: 1,
            eclasses: interp.div_sites_checked,
        }
    } else {
        ProofVerdict::Unknown {
            reason: interp.div_zero_risks.join("; "),
        }
    };

    let finite_output =
        if all_finite && interp.domain_faults.is_empty() && interp.div_zero_risks.is_empty() {
            ProofVerdict::Proved {
                rules_used: vec!["interval_finiteness_soundness".to_owned()],
                iterations: 1,
                eclasses: output_bounds.iter().map(|b| b.scalars.len()).sum(),
            }
        } else {
            let mut reasons = non_finite_reasons;
            reasons.extend(interp.domain_faults.clone());
            reasons.extend(interp.div_zero_risks.clone());
            ProofVerdict::Unknown {
                reason: reasons.join("; "),
            }
        };

    // 2. Reduction laws for `Mode::Reduce`.
    let reduce_laws = prove_reduce_laws(module, limits);

    // 3. User-supplied symbolic conservation & inequality invariants.
    let inv_proofs: Vec<InvariantProof> = invariants
        .iter()
        .map(|expr_text| InvariantProof {
            expression: expr_text.clone(),
            verdict: prove_invariant(&opt, &results, assumptions, expr_text, limits),
        })
        .collect();

    ProofCertificate {
        kernel: module.manifest.id.clone(),
        semantic_hash,
        no_div_zero,
        div_sites_checked: interp.div_sites_checked,
        finite_output,
        output_bounds,
        reduce_laws,
        invariants: inv_proofs,
    }
}

// ── Path-Sensitive Interval Abstract Interpreter ─────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AbsBool {
    AlwaysTrue,
    AlwaysFalse,
    Unknown,
}

impl AbsBool {
    fn not(self) -> Self {
        match self {
            Self::AlwaysTrue => Self::AlwaysFalse,
            Self::AlwaysFalse => Self::AlwaysTrue,
            Self::Unknown => Self::Unknown,
        }
    }
    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::AlwaysFalse, _) | (_, Self::AlwaysFalse) => Self::AlwaysFalse,
            (Self::AlwaysTrue, Self::AlwaysTrue) => Self::AlwaysTrue,
            _ => Self::Unknown,
        }
    }
    fn or(self, other: Self) -> Self {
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
struct AbsScalar {
    iv: Interval,
    nonzero: bool,
    min_abs: f64,
}

impl AbsScalar {
    fn from_interval(iv: Interval) -> Self {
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

    fn join(self, other: Self) -> Self {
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

    fn with_min_abs(self, bound: f64) -> Self {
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

    fn with_nonzero(self, is_int: bool) -> Self {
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

    fn neg(self) -> Self {
        Self {
            iv: self.iv.neg(),
            nonzero: self.nonzero,
            min_abs: self.min_abs,
        }
    }

    fn abs(self) -> Self {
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

    fn square(self) -> Self {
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

    fn mul(self, other: Self) -> Self {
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

    fn div(self, other: Self) -> (Self, bool) {
        if !other.iv.contains_zero() {
            let (q, safe) = self.iv.div(other.iv);
            return (Self::from_interval(q), safe);
        }
        if !other.iv.may_be_nan && other.min_abs > 0.0 {
            let r_bound = 1.0 / other.min_abs;
            if !r_bound.is_finite() || r_bound > f32::MAX as f64 {
                return (
                    Self::from_interval(Interval {
                        lo: f64::NEG_INFINITY,
                        hi: f64::INFINITY,
                        may_be_nan: self.iv.may_be_nan,
                        may_be_inf: true,
                    }),
                    true,
                );
            }
            let recip = Interval::range(-r_bound, r_bound);
            return (Self::from_interval(self.iv.mul(recip)), true);
        }
        if !other.iv.may_be_nan && other.nonzero {
            return (
                Self::from_interval(Interval {
                    lo: f64::NEG_INFINITY,
                    hi: f64::INFINITY,
                    may_be_nan: self.iv.may_be_nan,
                    may_be_inf: true,
                }),
                true,
            );
        }
        (Self::from_interval(Interval::top()), false)
    }
}

#[derive(Clone, Debug)]
enum AbsVal {
    Scalar(AbsScalar),
    Bool(AbsBool),
    Aggregate(Vec<AbsVal>),
}

impl AbsVal {
    fn scalar(iv: Interval) -> Self {
        Self::Scalar(AbsScalar::from_interval(iv))
    }

    fn as_scalar(&self) -> AbsScalar {
        match self {
            Self::Scalar(s) => *s,
            Self::Bool(AbsBool::AlwaysTrue) => AbsScalar::from_interval(Interval::point(1.0)),
            Self::Bool(AbsBool::AlwaysFalse) => AbsScalar::from_interval(Interval::point(0.0)),
            Self::Bool(AbsBool::Unknown) => AbsScalar::from_interval(Interval::range(0.0, 1.0)),
            Self::Aggregate(_) => AbsScalar::from_interval(Interval::top()),
        }
    }

    fn as_interval(&self) -> Interval {
        self.as_scalar().iv
    }

    fn as_bool(&self) -> AbsBool {
        match self {
            Self::Bool(b) => *b,
            _ => AbsBool::Unknown,
        }
    }

    fn join(&self, other: &Self) -> Self {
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

    fn flatten_intervals(&self) -> Vec<Interval> {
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

    fn extract(&self, idx: usize) -> Self {
        match self {
            Self::Aggregate(xs) => xs
                .get(idx)
                .cloned()
                .unwrap_or_else(|| Self::scalar(Interval::top())),
            other => other.clone(),
        }
    }

    fn map_scalars(&self, f: &mut impl FnMut(Interval) -> Interval) -> Self {
        match self {
            Self::Scalar(s) => Self::scalar(f(s.iv)),
            Self::Bool(_) => self.clone(),
            Self::Aggregate(xs) => Self::Aggregate(xs.iter().map(|x| x.map_scalars(f)).collect()),
        }
    }

    fn map_abs(&self, f: &mut impl FnMut(AbsScalar) -> AbsScalar) -> Self {
        match self {
            Self::Scalar(s) => Self::Scalar(f(*s)),
            Self::Bool(_) => self.clone(),
            Self::Aggregate(xs) => Self::Aggregate(xs.iter().map(|x| x.map_abs(f)).collect()),
        }
    }

    fn zip_scalars(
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

    fn zip_abs(&self, other: &Self, f: &mut impl FnMut(AbsScalar, AbsScalar) -> AbsScalar) -> Self {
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

struct IntervalInterp<'a> {
    module: &'a Module,
    assumptions: &'a ProofAssumptions,
    div_sites_checked: usize,
    div_zero_risks: Vec<String>,
    domain_faults: Vec<String>,
    unroll_budget: usize,
}

impl<'a> IntervalInterp<'a> {
    fn new(module: &'a Module, assumptions: &'a ProofAssumptions) -> Self {
        Self {
            module,
            assumptions,
            div_sites_checked: 0,
            div_zero_risks: Vec::new(),
            domain_faults: Vec::new(),
            unroll_budget: 2048,
        }
    }

    fn abstract_of_type(&self, ty: Type, base_interval: Interval) -> AbsVal {
        match ty {
            Type::Bool => AbsVal::Bool(AbsBool::Unknown),
            Type::Int => AbsVal::scalar(base_interval.clamp_i32()),
            Type::Long => AbsVal::scalar(base_interval.clamp_i64()),
            Type::Float | Type::Double => AbsVal::scalar(base_interval),
            Type::Vector(s, n) => {
                let elem = self.abstract_of_type(Type::Scalar(s), base_interval);
                AbsVal::Aggregate(vec![elem; usize::from(n)])
            }
            Type::Matrix(s, n) => {
                let col = self.abstract_of_type(Type::Vector(s, n), base_interval);
                AbsVal::Aggregate(vec![col; usize::from(n)])
            }
            Type::Struct(idx) => {
                if let Some(def) = self.module.structs.get(idx as usize) {
                    AbsVal::Aggregate(
                        def.fields
                            .iter()
                            .map(|f| self.abstract_of_type(f.ty, base_interval))
                            .collect(),
                    )
                } else {
                    AbsVal::scalar(Interval::top())
                }
            }
        }
    }

    fn encoding_interval(enc: Encoding, ty: Type) -> Interval {
        match enc {
            Encoding::Unorm8 | Encoding::Unorm16 => Interval::range(0.0, 1.0),
            Encoding::Snorm8 => Interval::range(-1.0, 1.0),
            Encoding::U8 => Interval::range(0.0, 255.0),
            Encoding::I8 => Interval::range(-128.0, 127.0),
            Encoding::U16 => Interval::range(0.0, 65535.0),
            Encoding::I16 => Interval::range(-32768.0, 32767.0),
            Encoding::F16 => Interval::range(-65504.0, 65504.0),
            Encoding::Word if ty == Type::Int => Interval::i32_range(),
            Encoding::Word => Interval::any_finite(),
        }
    }

    fn input_abs(&self, input_idx: u32) -> AbsVal {
        let Some(port) = self.module.manifest.inputs.get(input_idx as usize) else {
            return AbsVal::scalar(Interval::top());
        };
        let encodings = port.ty.schema.encodings();
        let mut cursor = 0usize;
        self.build_named_abs(port.ty.element, &port.name, &mut |full_name, leaf_ty| {
            let enc = encodings.get(cursor).copied().unwrap_or(Encoding::Word);
            cursor += 1;
            if let Some(&(lo, hi)) = self
                .assumptions
                .ranges
                .get(full_name)
                .or_else(|| self.assumptions.ranges.get(&port.name))
            {
                Interval::range(lo, hi)
            } else {
                Self::encoding_interval(enc, leaf_ty)
            }
        })
    }

    fn param_abs(&self, param_idx: u32) -> AbsVal {
        let Some(param) = self.module.manifest.params.get(param_idx as usize) else {
            return AbsVal::scalar(Interval::top());
        };
        self.build_named_abs(param.ty, &param.name, &mut |full_name, leaf_ty| {
            if let Some(&(lo, hi)) = self
                .assumptions
                .ranges
                .get(full_name)
                .or_else(|| self.assumptions.ranges.get(&param.name))
            {
                Interval::range(lo, hi)
            } else if leaf_ty == Type::Int {
                Interval::i32_range()
            } else {
                Interval::any_finite()
            }
        })
    }

    fn build_named_abs(
        &self,
        ty: Type,
        prefix: &str,
        leaf: &mut impl FnMut(&str, Type) -> Interval,
    ) -> AbsVal {
        match ty {
            Type::Bool => AbsVal::Bool(AbsBool::Unknown),
            Type::Float | Type::Double | Type::Int | Type::Long => AbsVal::scalar(leaf(prefix, ty)),
            Type::Vector(s, n) => {
                let lanes = ["x", "y", "z", "w"];
                let mut parts = Vec::with_capacity(usize::from(n));
                for &lane in lanes.iter().take(usize::from(n)) {
                    let sub = format!("{prefix}.{lane}");
                    parts.push(self.build_named_abs(Type::Scalar(s), &sub, leaf));
                }
                AbsVal::Aggregate(parts)
            }
            Type::Matrix(s, n) => {
                let mut cols = Vec::with_capacity(usize::from(n));
                for c in 0..usize::from(n) {
                    let sub = format!("{prefix}.{c}");
                    cols.push(self.build_named_abs(Type::Vector(s, n), &sub, leaf));
                }
                AbsVal::Aggregate(cols)
            }
            Type::Struct(idx) => {
                if let Some(def) = self.module.structs.get(idx as usize) {
                    let mut parts = Vec::with_capacity(def.fields.len());
                    for field in &def.fields {
                        let sub = format!("{prefix}.{}", field.name);
                        parts.push(self.build_named_abs(field.ty, &sub, leaf));
                    }
                    AbsVal::Aggregate(parts)
                } else {
                    AbsVal::scalar(Interval::top())
                }
            }
        }
    }

    fn abs_const(val: &Value) -> AbsVal {
        match val {
            Value::Float(v) => AbsVal::scalar(Interval::point(f64::from(*v))),
            Value::Double(v) => AbsVal::scalar(Interval::point(*v)),
            Value::Int(v) => AbsVal::scalar(Interval::point(f64::from(*v))),
            Value::Long(v) => AbsVal::scalar(Interval::point(*v as f64)),
            Value::Bool(b) => AbsVal::Bool(if *b {
                AbsBool::AlwaysTrue
            } else {
                AbsBool::AlwaysFalse
            }),
            Value::Vec2(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::Vec3(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::Vec4(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::IVec2(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::IVec3(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::IVec4(a) => AbsVal::Aggregate(
                a.iter()
                    .map(|v| AbsVal::scalar(Interval::point(f64::from(*v))))
                    .collect(),
            ),
            Value::Record(fields) => {
                AbsVal::Aggregate(fields.iter().map(Self::abs_const).collect())
            }
            _ => AbsVal::scalar(Interval::any_finite()),
        }
    }

    fn eval_function(&mut self, func: &Function, args: &[AbsVal]) -> Vec<AbsVal> {
        let mut env: HashMap<ValueId, AbsVal> = HashMap::new();
        let mut ops: HashMap<ValueId, Op> = HashMap::new();
        let mut types: HashMap<ValueId, Type> = HashMap::new();
        self.eval_slice(&func.body, args, None, None, &mut env, &mut ops, &mut types);
        func.results
            .iter()
            .map(|r| {
                env.get(r)
                    .cloned()
                    .unwrap_or_else(|| AbsVal::scalar(Interval::top()))
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_block(
        &mut self,
        block: &Block,
        args: &[AbsVal],
        carried: Option<&AbsVal>,
        index: Option<Interval>,
        env: &mut HashMap<ValueId, AbsVal>,
        ops: &mut HashMap<ValueId, Op>,
        types: &mut HashMap<ValueId, Type>,
    ) -> AbsVal {
        self.eval_slice(&block.body, args, carried, index, env, ops, types);
        env.get(&block.result)
            .cloned()
            .unwrap_or_else(|| AbsVal::scalar(Interval::top()))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_slice(
        &mut self,
        instructions: &[Instruction],
        args: &[AbsVal],
        carried: Option<&AbsVal>,
        index: Option<Interval>,
        env: &mut HashMap<ValueId, AbsVal>,
        ops: &mut HashMap<ValueId, Op>,
        types: &mut HashMap<ValueId, Type>,
    ) {
        for inst in instructions {
            ops.insert(inst.id, inst.op.clone());
            types.insert(inst.id, inst.ty);
            let val = self.eval_inst(inst, args, carried, index, env, ops, types);
            env.insert(inst.id, val);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_inst(
        &mut self,
        inst: &Instruction,
        args: &[AbsVal],
        carried: Option<&AbsVal>,
        index: Option<Interval>,
        env: &mut HashMap<ValueId, AbsVal>,
        ops: &mut HashMap<ValueId, Op>,
        types: &mut HashMap<ValueId, Type>,
    ) -> AbsVal {
        let get = |env: &HashMap<ValueId, AbsVal>, id: ValueId| -> AbsVal {
            env.get(&id)
                .cloned()
                .unwrap_or_else(|| AbsVal::scalar(Interval::top()))
        };
        match &inst.op {
            Op::Const(v) => Self::abs_const(v),
            Op::Param(i) => self.param_abs(*i),
            Op::Arg(i) => args
                .get(*i as usize)
                .cloned()
                .unwrap_or_else(|| self.abstract_of_type(inst.ty, Interval::any_finite())),
            Op::Sample(i) | Op::At(i, _) | Op::AtLinear(i, _) | Op::AtFiltered { input: i, .. } => {
                self.input_abs(*i)
            }
            Op::Part { input, path, .. } => {
                let mut cur = self.input_abs(*input);
                for step in path {
                    match step {
                        crate::Step::Field(k) => cur = cur.extract(*k as usize),
                        crate::Step::Index(_) => {
                            cur = self.abstract_of_type(inst.ty, Interval::any_finite());
                            break;
                        }
                    }
                }
                cur
            }
            Op::Domain => self.abstract_of_type(inst.ty, Interval::positive_extent()),
            Op::Coord
            | Op::Element
            | Op::Count(_)
            | Op::Size(_)
            | Op::Time
            | Op::Clock
            | Op::Rate
            | Op::Queued
            | Op::Scale
            | Op::Window
            | Op::Pads
            | Op::Lane => self.abstract_of_type(inst.ty, Interval::non_negative()),
            Op::Pointer | Op::Wheel | Op::Stick(_) => {
                self.abstract_of_type(inst.ty, Interval::any_finite())
            }
            Op::PointerDown | Op::Button(_) | Op::Key(_) => AbsVal::Bool(AbsBool::Unknown),
            Op::Typed(_) => AbsVal::scalar(Interval::range(0.0, 1_114_111.0)),
            Op::Carried => carried
                .cloned()
                .unwrap_or_else(|| self.abstract_of_type(inst.ty, Interval::any_finite())),
            Op::Index => AbsVal::scalar(index.unwrap_or_else(Interval::non_negative)),
            Op::Unary(UnaryOp::Neg, a) => get(env, *a).map_abs(&mut |s| s.neg()),
            Op::Unary(UnaryOp::Not, a) => AbsVal::Bool(get(env, *a).as_bool().not()),
            Op::Binary(op, a, b) => {
                let va = get(env, *a);
                let vb = get(env, *b);
                if a == b {
                    match op {
                        BinaryOp::Mul => return va.map_abs(&mut |x| x.square()),
                        BinaryOp::Sub => {
                            return va.map_scalars(&mut |x| {
                                if x.is_finite() {
                                    Interval::point(0.0)
                                } else {
                                    Interval::top()
                                }
                            });
                        }
                        _ => {}
                    }
                }
                if *op == BinaryOp::Mul {
                    if matches!(ops.get(a), Some(Op::Unary(UnaryOp::Neg, x)) if x == b) {
                        return vb.map_abs(&mut |x| x.square().neg());
                    }
                    if matches!(ops.get(b), Some(Op::Unary(UnaryOp::Neg, x)) if x == a) {
                        return va.map_abs(&mut |x| x.square().neg());
                    }
                }
                self.eval_binary(inst.id, inst.ty, *op, &va, &vb)
            }
            Op::Construct(parts) => AbsVal::Aggregate(parts.iter().map(|&p| get(env, p)).collect()),
            Op::Extract(src, idx) => get(env, *src).extract(*idx as usize),
            Op::Subscript(_, _) => self.abstract_of_type(inst.ty, Interval::any_finite()),
            Op::Call(callee, cargs) => {
                let cv: Vec<AbsVal> = cargs.iter().map(|&a| get(env, a)).collect();
                if let Some(func) = self.module.functions.get(*callee as usize) {
                    let res = self.eval_function(func, &cv);
                    res.into_iter()
                        .next()
                        .unwrap_or_else(|| self.abstract_of_type(inst.ty, Interval::top()))
                } else {
                    self.abstract_of_type(inst.ty, Interval::top())
                }
            }
            Op::Intrinsic(intr, iargs) => {
                let ivs: Vec<AbsVal> = iargs.iter().map(|&a| get(env, a)).collect();
                self.eval_intrinsic(inst.id, inst.ty, *intr, &ivs)
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                let cval = get(env, *condition).as_bool();
                match cval {
                    AbsBool::AlwaysTrue => {
                        let mut then_env = env.clone();
                        refine_for_condition(*condition, true, ops, types, &mut then_env);
                        self.eval_block(then, args, carried, index, &mut then_env, ops, types)
                    }
                    AbsBool::AlwaysFalse => {
                        let mut else_env = env.clone();
                        refine_for_condition(*condition, false, ops, types, &mut else_env);
                        self.eval_block(otherwise, args, carried, index, &mut else_env, ops, types)
                    }
                    AbsBool::Unknown => {
                        let mut then_env = env.clone();
                        refine_for_condition(*condition, true, ops, types, &mut then_env);
                        let t_res =
                            self.eval_block(then, args, carried, index, &mut then_env, ops, types);

                        let mut else_env = env.clone();
                        refine_for_condition(*condition, false, ops, types, &mut else_env);
                        let e_res = self.eval_block(
                            otherwise,
                            args,
                            carried,
                            index,
                            &mut else_env,
                            ops,
                            types,
                        );
                        t_res.join(&e_res)
                    }
                }
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                let mut acc = {
                    let mut e = env.clone();
                    self.eval_block(otherwise, args, carried, index, &mut e, ops, types)
                };
                for (vals, block) in arms {
                    let mut e = env.clone();
                    if let (Some(&lo), Some(&hi)) = (vals.iter().min(), vals.iter().max())
                        && let Some(prev) = e.get(scrutinee).cloned()
                    {
                        let refined = prev
                            .as_interval()
                            .intersect(Interval::range(f64::from(lo), f64::from(hi)));
                        e.insert(*scrutinee, AbsVal::scalar(refined));
                    }
                    let arm_val = self.eval_block(block, args, carried, index, &mut e, ops, types);
                    acc = acc.join(&arm_val);
                }
                acc
            }
            Op::Loop {
                count,
                bound,
                init,
                until,
                body,
            } => {
                let mut state = get(env, *init);
                let eff_count = match bound {
                    Some(b_id) => {
                        let biv = get(env, *b_id).as_interval();
                        if biv.is_finite() {
                            let b_hi = biv.hi.max(0.0).floor();
                            if b_hi < f64::from(*count) {
                                b_hi as u32
                            } else {
                                *count
                            }
                        } else {
                            *count
                        }
                    }
                    None => *count,
                };
                let count_usize = eff_count as usize;
                if count_usize <= 256 && count_usize <= self.unroll_budget {
                    self.unroll_budget -= count_usize;
                    let mut exited: Option<AbsVal> = if bound.is_some() {
                        Some(state.clone())
                    } else {
                        None
                    };
                    let mut reachable = true;
                    for iter in 0..eff_count {
                        let idx = Interval::point(f64::from(iter));
                        if let Some(until_block) = until {
                            let mut ue = env.clone();
                            let uval = self.eval_block(
                                until_block,
                                args,
                                Some(&state),
                                Some(idx),
                                &mut ue,
                                ops,
                                types,
                            );
                            match uval.as_bool() {
                                AbsBool::AlwaysTrue => {
                                    exited = Some(match exited {
                                        Some(prev) => prev.join(&state),
                                        None => state.clone(),
                                    });
                                    reachable = false;
                                    break;
                                }
                                AbsBool::AlwaysFalse => {}
                                AbsBool::Unknown => {
                                    exited = Some(match exited {
                                        Some(prev) => prev.join(&state),
                                        None => state.clone(),
                                    });
                                }
                            }
                        }
                        let mut e = env.clone();
                        state = self.eval_block(
                            body,
                            args,
                            Some(&state),
                            Some(idx),
                            &mut e,
                            ops,
                            types,
                        );
                        if bound.is_some() {
                            exited = Some(match exited {
                                Some(prev) => prev.join(&state),
                                None => state.clone(),
                            });
                        }
                    }
                    match (exited, reachable) {
                        (Some(ex), true) => ex.join(&state),
                        (Some(ex), false) => ex,
                        (None, _) => state,
                    }
                } else {
                    let max_idx = Interval::range(0.0, f64::from(eff_count.saturating_sub(1)));
                    let mut widened = state.clone();
                    let mut converged = false;
                    let mut additive_bounds: Option<AbsVal> = None;
                    for step in 0..10 {
                        if let Some(until_block) = until {
                            let mut ue = env.clone();
                            let _ = self.eval_block(
                                until_block,
                                args,
                                Some(&widened),
                                Some(max_idx),
                                &mut ue,
                                ops,
                                types,
                            );
                        }
                        let mut e = env.clone();
                        let next = self.eval_block(
                            body,
                            args,
                            Some(&widened),
                            Some(max_idx),
                            &mut e,
                            ops,
                            types,
                        );
                        if step == 0 {
                            additive_bounds = extract_additive_loop_bounds(
                                body,
                                inst.ty,
                                eff_count,
                                &state,
                                &e,
                                &self.module.structs,
                            );
                        }
                        let mut joined = widened.join(&next);
                        if let Some(add_b) = &additive_bounds {
                            joined = apply_additive_bounds(&joined, add_b);
                        }
                        if intervals_equal(&widened, &joined) {
                            widened = joined;
                            converged = true;
                            break;
                        }
                        widened = if step < 3 {
                            joined
                        } else {
                            let w =
                                widen_for_type(inst.ty, &widened, &joined, &self.module.structs);
                            if let Some(add_b) = &additive_bounds {
                                apply_additive_bounds(&w, add_b)
                            } else {
                                w
                            }
                        };
                    }
                    if !converged {
                        widened = fallback_top_for_type(inst.ty, &self.module.structs);
                        if let Some(until_block) = until {
                            let mut ue = env.clone();
                            let _ = self.eval_block(
                                until_block,
                                args,
                                Some(&widened),
                                Some(max_idx),
                                &mut ue,
                                ops,
                                types,
                            );
                        }
                        let mut e = env.clone();
                        let _ = self.eval_block(
                            body,
                            args,
                            Some(&widened),
                            Some(max_idx),
                            &mut e,
                            ops,
                            types,
                        );
                    }
                    widened
                }
            }
            Op::Each { count, body } => {
                let idx_iv = Interval::range(0.0, f64::from((*count).saturating_sub(1)));
                let mut e = env.clone();
                let elem = self.eval_block(body, args, carried, Some(idx_iv), &mut e, ops, types);
                AbsVal::Aggregate(vec![elem; *count as usize])
            }
            Op::Put(_, _, v) | Op::Emit(v) | Op::Exchange(v, _) => get(env, *v),
            Op::Spend(_) => AbsVal::scalar(Interval::non_negative()),
            Op::Look | Op::Meet(_) => AbsVal::Bool(AbsBool::Unknown),
            Op::Lanes { body } => {
                let mut e = env.clone();
                self.eval_block(body, args, carried, index, &mut e, ops, types)
            }
        }
    }

    fn eval_binary(
        &mut self,
        id: ValueId,
        ty: Type,
        op: BinaryOp,
        a: &AbsVal,
        b: &AbsVal,
    ) -> AbsVal {
        let clamp_int = |iv: Interval| -> Interval {
            match ty.scalar() {
                Some(Type::Int) => iv.clamp_i32(),
                Some(Type::Long) => iv.clamp_i64(),
                _ => iv,
            }
        };
        match op {
            BinaryOp::Add => a.zip_scalars(b, &mut |x, y| clamp_int(x.add(y))),
            BinaryOp::Sub => a.zip_scalars(b, &mut |x, y| clamp_int(x.sub(y))),
            BinaryOp::Mul => a.zip_abs(b, &mut |x, y| {
                let mut m = x.mul(y);
                m.iv = clamp_int(m.iv);
                if m.iv.contains_zero() && !m.nonzero {
                    m.min_abs = 0.0;
                }
                m
            }),
            BinaryOp::Div | BinaryOp::Rem => {
                self.div_sites_checked += 1;
                let mut any_zero = false;
                let res = a.zip_abs(b, &mut |x, y| {
                    let (q, safe) = x.div(y);
                    if !safe {
                        any_zero = true;
                    }
                    if op == BinaryOp::Rem && safe && y.iv.is_finite() {
                        let bound = y.iv.abs().hi;
                        AbsScalar::from_interval(Interval::range(-bound, bound))
                    } else {
                        q
                    }
                });
                if any_zero {
                    let bi = b.as_interval();
                    self.div_zero_risks.push(format!(
                        "{id}: divisor interval [{}, {}] contains 0",
                        bi.lo, bi.hi
                    ));
                }
                res
            }
            BinaryOp::BitAnd => a.zip_scalars(b, &mut |x, y| {
                let x_nn = x.is_finite() && x.lo >= 0.0;
                let y_nn = y.is_finite() && y.lo >= 0.0;
                match (x_nn, y_nn) {
                    (true, true) => Interval::range(0.0, x.hi.min(y.hi)),
                    (true, false) => Interval::range(0.0, x.hi),
                    (false, true) => Interval::range(0.0, y.hi),
                    (false, false) => Interval::any_finite(),
                }
            }),
            BinaryOp::Shl => a.zip_scalars(b, &mut |x, y| {
                if x.is_finite() && y.is_finite() && x.lo >= 0.0 && y.lo >= 0.0 && y.hi <= 30.0 {
                    let lo = x.lo.trunc() * (1u64 << (y.lo.trunc() as u32)) as f64;
                    let hi = x.hi.trunc() * (1u64 << (y.hi.trunc() as u32)) as f64;
                    if hi <= i32::MAX as f64 {
                        return Interval::range(lo, hi);
                    }
                }
                Interval::any_finite()
            }),
            BinaryOp::Shr => a.zip_scalars(b, &mut |x, y| {
                if x.is_finite()
                    && y.is_finite()
                    && x.lo >= 0.0
                    && x.hi <= i32::MAX as f64
                    && y.lo >= 0.0
                    && y.hi <= 31.0
                {
                    let lo = ((x.lo.trunc() as i64) >> (y.hi.trunc() as u32)) as f64;
                    let hi = ((x.hi.trunc() as i64) >> (y.lo.trunc() as u32)) as f64;
                    return Interval::range(lo, hi);
                }
                Interval::any_finite()
            }),
            BinaryOp::Ushr => a.zip_scalars(b, &mut |_, y| {
                if y.is_finite() && y.lo >= 1.0 && y.hi <= 31.0 {
                    Interval::range(0.0, f64::from(u32::MAX >> (y.lo.trunc() as u32)))
                } else {
                    Interval::any_finite()
                }
            }),
            BinaryOp::Less => {
                let (x, y) = (a.as_interval(), b.as_interval());
                AbsVal::Bool(if x.is_finite() && y.is_finite() {
                    if x.hi < y.lo {
                        AbsBool::AlwaysTrue
                    } else if x.lo >= y.hi {
                        AbsBool::AlwaysFalse
                    } else {
                        AbsBool::Unknown
                    }
                } else {
                    AbsBool::Unknown
                })
            }
            BinaryOp::LessEqual => {
                let (x, y) = (a.as_interval(), b.as_interval());
                AbsVal::Bool(if x.is_finite() && y.is_finite() {
                    if x.hi <= y.lo {
                        AbsBool::AlwaysTrue
                    } else if x.lo > y.hi {
                        AbsBool::AlwaysFalse
                    } else {
                        AbsBool::Unknown
                    }
                } else {
                    AbsBool::Unknown
                })
            }
            BinaryOp::Greater => self.eval_binary(id, ty, BinaryOp::Less, b, a),
            BinaryOp::GreaterEqual => self.eval_binary(id, ty, BinaryOp::LessEqual, b, a),
            BinaryOp::Equal => {
                let (x, y) = (a.as_interval(), b.as_interval());
                AbsVal::Bool(if x.is_finite() && y.is_finite() {
                    if x.lo == x.hi && y.lo == y.hi && x.lo == y.lo {
                        AbsBool::AlwaysTrue
                    } else if x.hi < y.lo || y.hi < x.lo {
                        AbsBool::AlwaysFalse
                    } else {
                        AbsBool::Unknown
                    }
                } else {
                    AbsBool::Unknown
                })
            }
            BinaryOp::NotEqual => AbsVal::Bool(
                self.eval_binary(id, ty, BinaryOp::Equal, a, b)
                    .as_bool()
                    .not(),
            ),
            BinaryOp::And => AbsVal::Bool(a.as_bool().and(b.as_bool())),
            BinaryOp::Or => AbsVal::Bool(a.as_bool().or(b.as_bool())),
            _ => a.zip_scalars(b, &mut |_, _| Interval::any_finite()),
        }
    }

    fn eval_intrinsic(
        &mut self,
        id: ValueId,
        ty: Type,
        intr: Intrinsic,
        args: &[AbsVal],
    ) -> AbsVal {
        match (intr, args) {
            (Intrinsic::StopGrad, [x]) => x.clone(),
            (Intrinsic::Abs, [x]) => x.map_abs(&mut |s| s.abs()),
            (Intrinsic::Sin | Intrinsic::Cos, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(-1.0, 1.0)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Tanh | Intrinsic::Sign, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(-1.0, 1.0)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Cosh, [x]) => x.map_scalars(&mut |iv| {
                let max_abs = iv.lo.abs().max(iv.hi.abs());
                if iv.is_finite() && max_abs <= 80.0 {
                    let min_abs = if iv.lo <= 0.0 && iv.hi >= 0.0 {
                        0.0
                    } else {
                        iv.lo.abs().min(iv.hi.abs())
                    };
                    Interval::range(min_abs.cosh(), max_abs.cosh())
                } else {
                    Interval {
                        lo: 1.0,
                        hi: f64::INFINITY,
                        may_be_nan: iv.may_be_nan,
                        may_be_inf: true,
                    }
                }
            }),
            (Intrinsic::Atan, [x]) => x.map_scalars(&mut |iv| {
                if !iv.may_be_nan {
                    Interval::range(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Atan2, [y, x]) => y.zip_scalars(x, &mut |yi, xi| {
                if !yi.may_be_nan && !xi.may_be_nan {
                    Interval::range(-std::f64::consts::PI, std::f64::consts::PI)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Fract, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(0.0, 1.0)
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Floor, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(iv.lo.floor(), iv.hi.floor())
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Ceil, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(iv.lo.ceil(), iv.hi.ceil())
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Round, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(iv.lo.round(), iv.hi.round())
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Trunc, [x]) => x.map_scalars(&mut |iv| {
                if iv.is_finite() {
                    Interval::range(iv.lo.trunc(), iv.hi.trunc())
                } else {
                    Interval::top()
                }
            }),
            (Intrinsic::Sqrt, [x]) => {
                let mut neg_risk = false;
                let res = x.map_scalars(&mut |iv| {
                    if iv.may_be_nan || iv.lo < 0.0 {
                        neg_risk = true;
                        Interval::top()
                    } else if !iv.is_finite() {
                        Interval {
                            lo: iv.lo.sqrt(),
                            hi: f64::INFINITY,
                            may_be_nan: false,
                            may_be_inf: true,
                        }
                    } else {
                        Interval::range(iv.lo.sqrt(), iv.hi.sqrt())
                    }
                });
                if neg_risk {
                    self.domain_faults
                        .push(format!("{id}: sqrt operand may be negative"));
                }
                res
            }
            (Intrinsic::Log | Intrinsic::Log2, [x]) => {
                let mut dom_risk = false;
                let res = x.map_scalars(&mut |iv| {
                    if iv.may_be_nan || iv.lo <= 0.0 {
                        dom_risk = true;
                        Interval::top()
                    } else if !iv.is_finite() {
                        let lo = if intr == Intrinsic::Log {
                            iv.lo.ln()
                        } else {
                            iv.lo.log2()
                        };
                        Interval {
                            lo,
                            hi: f64::INFINITY,
                            may_be_nan: false,
                            may_be_inf: true,
                        }
                    } else if intr == Intrinsic::Log {
                        Interval::range(iv.lo.ln(), iv.hi.ln())
                    } else {
                        Interval::range(iv.lo.log2(), iv.hi.log2())
                    }
                });
                if dom_risk {
                    self.domain_faults
                        .push(format!("{id}: log operand may be <= 0"));
                }
                res
            }
            (Intrinsic::Asin | Intrinsic::Acos, [x]) => {
                let mut dom_risk = false;
                let res = x.map_scalars(&mut |iv| {
                    if !iv.is_finite() || iv.lo < -1.0 || iv.hi > 1.0 {
                        dom_risk = true;
                        Interval::top()
                    } else if intr == Intrinsic::Asin {
                        Interval::range(iv.lo.asin(), iv.hi.asin())
                    } else {
                        Interval::range(iv.hi.acos(), iv.lo.acos())
                    }
                });
                if dom_risk {
                    self.domain_faults
                        .push(format!("{id}: inverse trig operand may exceed [-1, 1]"));
                }
                res
            }
            (Intrinsic::Exp, [x]) => x.map_scalars(&mut |iv| {
                if !iv.may_be_nan && iv.hi <= 80.0 {
                    Interval::range(iv.lo.exp(), iv.hi.exp())
                } else {
                    Interval {
                        lo: 0.0,
                        hi: f64::INFINITY,
                        may_be_nan: iv.may_be_nan,
                        may_be_inf: true,
                    }
                }
            }),
            (Intrinsic::Exp2, [x]) => x.map_scalars(&mut |iv| {
                if !iv.may_be_nan && iv.hi <= 120.0 {
                    Interval::range(iv.lo.exp2(), iv.hi.exp2())
                } else {
                    Interval {
                        lo: 0.0,
                        hi: f64::INFINITY,
                        may_be_nan: iv.may_be_nan,
                        may_be_inf: true,
                    }
                }
            }),
            (Intrinsic::Pow, [base, exp]) => base.zip_scalars(exp, &mut |b, e| {
                if b.is_finite() && e.is_finite() {
                    if b.lo >= 0.0 && e.lo == 0.0 && e.hi == 0.0 {
                        return Interval::point(1.0);
                    }
                    if b.lo > 0.0 || (b.lo >= 0.0 && e.lo > 0.0) {
                        let c1 = b.lo.powf(e.lo);
                        let c2 = b.lo.powf(e.hi);
                        let c3 = b.hi.powf(e.lo);
                        let c4 = b.hi.powf(e.hi);
                        let lo = c1.min(c2).min(c3).min(c4);
                        let hi = c1.max(c2).max(c3).max(c4);
                        if lo.is_finite()
                            && hi.is_finite()
                            && lo.abs() <= f32::MAX as f64
                            && hi.abs() <= f32::MAX as f64
                        {
                            return Interval::range(lo, hi);
                        }
                        return Interval {
                            lo: if lo.is_finite() { lo } else { 0.0 },
                            hi: f64::INFINITY,
                            may_be_nan: false,
                            may_be_inf: true,
                        };
                    }
                }
                Interval::any_finite()
            }),
            (Intrinsic::Min, [a, b]) => a.zip_scalars(b, &mut |x, y| x.min(y)),
            (Intrinsic::Max, [a, b]) => a.zip_scalars(b, &mut |x, y| x.max(y)),
            (Intrinsic::Step, [_, _]) => self.abstract_of_type(ty, Interval::range(0.0, 1.0)),
            (Intrinsic::Smoothstep, [_, _, _]) => {
                self.abstract_of_type(ty, Interval::range(0.0, 1.0))
            }
            (Intrinsic::Clamp, [x, lo, hi]) => {
                let lo_x = x.zip_scalars(lo, &mut |a, l| a.max(l));
                lo_x.zip_scalars(hi, &mut |a, h| a.min(h))
            }
            (Intrinsic::Fma, [a, b, c]) => {
                let prod = a.zip_scalars(b, &mut |x, y| x.mul(y));
                prod.zip_scalars(c, &mut |x, y| x.add(y))
            }
            (Intrinsic::Mix, [a, b, t]) => {
                let ti = t.as_interval();
                if ti.is_finite() && ti.lo >= 0.0 && ti.hi <= 1.0 {
                    a.zip_scalars(b, &mut |x, y| x.join(y))
                } else {
                    let diff = b.zip_scalars(a, &mut |x, y| x.sub(y));
                    let scaled = diff.zip_scalars(t, &mut |x, y| x.mul(y));
                    a.zip_scalars(&scaled, &mut |x, y| x.add(y))
                }
            }
            (Intrinsic::Popcount | Intrinsic::Clz | Intrinsic::Ctz, [_]) => {
                self.abstract_of_type(ty, Interval::range(0.0, 32.0))
            }
            (Intrinsic::Udiv | Intrinsic::Urem, [_, b]) => {
                self.div_sites_checked += 1;
                let bs = b.as_scalar();
                if bs.iv.contains_zero() && !bs.nonzero && bs.min_abs == 0.0 {
                    self.div_zero_risks
                        .push(format!("{id}: unsigned divisor may be 0"));
                }
                self.abstract_of_type(ty, Interval::non_negative())
            }
            (
                Intrinsic::ToFloat | Intrinsic::ToDouble | Intrinsic::ToInt | Intrinsic::ToLong,
                [x],
            ) => x.clone(),
            _ => self.abstract_of_type(ty, Interval::any_finite()),
        }
    }
}

fn is_integer_value(id: ValueId, types: &HashMap<ValueId, Type>) -> bool {
    matches!(types.get(&id).copied(), Some(Type::Int | Type::Long))
}

fn refine_abs_operand(
    abs_val_id: ValueId,
    eff: BinaryOp,
    bound: Interval,
    ops: &HashMap<ValueId, Op>,
    env: &mut HashMap<ValueId, AbsVal>,
) {
    let Some(Op::Intrinsic(Intrinsic::Abs, iargs)) = ops.get(&abs_val_id) else {
        return;
    };
    let Some(&inner_id) = iargs.first() else {
        return;
    };
    let Some(inner_prev) = env.get(&inner_id).map(AbsVal::as_scalar) else {
        return;
    };
    const EPS: f64 = 1.0e-12;
    match eff {
        BinaryOp::Greater if bound.lo >= 0.0 => {
            env.insert(
                inner_id,
                AbsVal::Scalar(inner_prev.with_min_abs(bound.lo + EPS)),
            );
        }
        BinaryOp::GreaterEqual if bound.lo > 0.0 => {
            env.insert(inner_id, AbsVal::Scalar(inner_prev.with_min_abs(bound.lo)));
        }
        BinaryOp::Less | BinaryOp::LessEqual if bound.hi >= 0.0 => {
            let narrowed = inner_prev
                .iv
                .intersect(Interval::range(-bound.hi, bound.hi));
            let mut next = AbsScalar::from_interval(narrowed);
            if inner_prev.nonzero {
                next.nonzero = true;
                next.min_abs = next.min_abs.max(inner_prev.min_abs);
            }
            env.insert(inner_id, AbsVal::Scalar(next));
        }
        BinaryOp::NotEqual if bound.lo == 0.0 && bound.hi == 0.0 => {
            env.insert(inner_id, AbsVal::Scalar(inner_prev.with_nonzero(false)));
        }
        _ => {}
    }
}

/// Path-sensitive branch refinement: narrows operand intervals in `env` based
/// on the truth (`taken`) of a comparison or `&&` conjunction.
fn refine_for_condition(
    cond: ValueId,
    taken: bool,
    ops: &HashMap<ValueId, Op>,
    types: &HashMap<ValueId, Type>,
    env: &mut HashMap<ValueId, AbsVal>,
) {
    let Some(op) = ops.get(&cond).cloned() else {
        return;
    };
    match op {
        Op::Unary(UnaryOp::Not, inner) => {
            refine_for_condition(inner, !taken, ops, types, env);
        }
        Op::Binary(BinaryOp::And, a, b) if taken => {
            refine_for_condition(a, true, ops, types, env);
            refine_for_condition(b, true, ops, types, env);
        }
        Op::Binary(BinaryOp::Or, a, b) if !taken => {
            refine_for_condition(a, false, ops, types, env);
            refine_for_condition(b, false, ops, types, env);
        }
        Op::Binary(cmp, lhs, rhs) => {
            let eff = if taken {
                cmp
            } else {
                match cmp {
                    BinaryOp::Less => BinaryOp::GreaterEqual,
                    BinaryOp::LessEqual => BinaryOp::Greater,
                    BinaryOp::Greater => BinaryOp::LessEqual,
                    BinaryOp::GreaterEqual => BinaryOp::Less,
                    BinaryOp::Equal => BinaryOp::NotEqual,
                    BinaryOp::NotEqual => BinaryOp::Equal,
                    other => other,
                }
            };
            let lv = env.get(&lhs).map(AbsVal::as_scalar);
            let rv = env.get(&rhs).map(AbsVal::as_scalar);
            let (Some(ls), Some(rs)) = (lv, rv) else {
                return;
            };
            let (li, ri) = (ls.iv, rs.iv);
            if li.may_be_nan || ri.may_be_nan {
                return;
            }
            const EPS: f64 = 1.0e-12;
            let update_scalar = |prev: AbsScalar, iv: Interval| -> AbsVal {
                let mut next = AbsScalar::from_interval(iv);
                if prev.nonzero {
                    next.nonzero = true;
                    next.min_abs = next.min_abs.max(prev.min_abs);
                }
                AbsVal::Scalar(next)
            };
            match eff {
                BinaryOp::Greater => {
                    let new_l = li.intersect(Interval::range(ri.eff_lo() + EPS, f64::INFINITY));
                    let new_r = ri.intersect(Interval::range(f64::NEG_INFINITY, li.eff_hi() - EPS));
                    env.insert(lhs, update_scalar(ls, new_l));
                    env.insert(rhs, update_scalar(rs, new_r));
                    refine_abs_operand(lhs, BinaryOp::Greater, ri, ops, env);
                    refine_abs_operand(rhs, BinaryOp::Less, li, ops, env);
                }
                BinaryOp::GreaterEqual => {
                    let new_l = li.intersect(Interval::range(ri.eff_lo(), f64::INFINITY));
                    let new_r = ri.intersect(Interval::range(f64::NEG_INFINITY, li.eff_hi()));
                    env.insert(lhs, update_scalar(ls, new_l));
                    env.insert(rhs, update_scalar(rs, new_r));
                    refine_abs_operand(lhs, BinaryOp::GreaterEqual, ri, ops, env);
                    refine_abs_operand(rhs, BinaryOp::LessEqual, li, ops, env);
                }
                BinaryOp::Less => {
                    let new_l = li.intersect(Interval::range(f64::NEG_INFINITY, ri.eff_hi() - EPS));
                    let new_r = ri.intersect(Interval::range(li.eff_lo() + EPS, f64::INFINITY));
                    env.insert(lhs, update_scalar(ls, new_l));
                    env.insert(rhs, update_scalar(rs, new_r));
                    refine_abs_operand(lhs, BinaryOp::Less, ri, ops, env);
                    refine_abs_operand(rhs, BinaryOp::Greater, li, ops, env);
                }
                BinaryOp::LessEqual => {
                    let new_l = li.intersect(Interval::range(f64::NEG_INFINITY, ri.eff_hi()));
                    let new_r = ri.intersect(Interval::range(li.eff_lo(), f64::INFINITY));
                    env.insert(lhs, update_scalar(ls, new_l));
                    env.insert(rhs, update_scalar(rs, new_r));
                    refine_abs_operand(lhs, BinaryOp::LessEqual, ri, ops, env);
                    refine_abs_operand(rhs, BinaryOp::GreaterEqual, li, ops, env);
                }
                BinaryOp::Equal => {
                    let inter = li.intersect(ri);
                    env.insert(lhs, update_scalar(ls, inter));
                    env.insert(rhs, update_scalar(rs, inter));
                }
                BinaryOp::NotEqual => {
                    if ri.is_finite() && ri.lo == 0.0 && ri.hi == 0.0 {
                        let is_int = is_integer_value(lhs, types);
                        env.insert(lhs, AbsVal::Scalar(ls.with_nonzero(is_int)));
                        refine_abs_operand(lhs, BinaryOp::NotEqual, ri, ops, env);
                    }
                    if li.is_finite() && li.lo == 0.0 && li.hi == 0.0 {
                        let is_int = is_integer_value(rhs, types);
                        env.insert(rhs, AbsVal::Scalar(rs.with_nonzero(is_int)));
                        refine_abs_operand(rhs, BinaryOp::NotEqual, li, ops, env);
                    }
                }
                _ => {}
            }
        }
        _ => {}
    }
}

/// Sound type-aware widening operator:
/// - `Int` widens to `[i32::MIN, i32::MAX]` (integers have no Inf/NaN).
/// - `Long` widens to `[i64::MIN, i64::MAX]` (finite in f64/f32).
/// - `Float` / `Double` widen growing endpoints directly to `±Inf` (`may_be_inf = true`),
///   preserving stable endpoints, already-converged sibling fields, and `!may_be_nan`.
fn widen_for_type(ty: Type, prev: &AbsVal, joined: &AbsVal, structs: &[StructDef]) -> AbsVal {
    match (ty, prev, joined) {
        (Type::Int, AbsVal::Scalar(a), AbsVal::Scalar(b)) => {
            if a.iv.lo.to_bits() == b.iv.lo.to_bits()
                && a.iv.hi.to_bits() == b.iv.hi.to_bits()
                && a.iv.may_be_nan == b.iv.may_be_nan
                && a.iv.may_be_inf == b.iv.may_be_inf
            {
                return AbsVal::Scalar(*b);
            }
            let lo = if b.iv.lo < a.iv.lo || !b.iv.is_finite() {
                f64::from(i32::MIN)
            } else {
                a.iv.lo
            };
            let hi = if b.iv.hi > a.iv.hi || !b.iv.is_finite() {
                f64::from(i32::MAX)
            } else {
                a.iv.hi
            };
            AbsVal::scalar(Interval::range(lo, hi).clamp_i32())
        }
        (Type::Long, AbsVal::Scalar(a), AbsVal::Scalar(b)) => {
            if a.iv.lo.to_bits() == b.iv.lo.to_bits()
                && a.iv.hi.to_bits() == b.iv.hi.to_bits()
                && a.iv.may_be_nan == b.iv.may_be_nan
                && a.iv.may_be_inf == b.iv.may_be_inf
            {
                return AbsVal::Scalar(*b);
            }
            let lo = if b.iv.lo < a.iv.lo || !b.iv.is_finite() {
                i64::MIN as f64
            } else {
                a.iv.lo
            };
            let hi = if b.iv.hi > a.iv.hi || !b.iv.is_finite() {
                i64::MAX as f64
            } else {
                a.iv.hi
            };
            AbsVal::scalar(Interval::range(lo, hi).clamp_i64())
        }
        (_, AbsVal::Scalar(a), AbsVal::Scalar(b)) => {
            if a.iv.lo.to_bits() == b.iv.lo.to_bits()
                && a.iv.hi.to_bits() == b.iv.hi.to_bits()
                && a.iv.may_be_nan == b.iv.may_be_nan
                && a.iv.may_be_inf == b.iv.may_be_inf
            {
                return AbsVal::Scalar(*b);
            }
            if b.iv.may_be_nan {
                return AbsVal::scalar(Interval::top());
            }
            let lo = if b.iv.lo < a.iv.lo || b.iv.may_be_neg_inf() {
                f64::NEG_INFINITY
            } else {
                a.iv.lo
            };
            let hi = if b.iv.hi > a.iv.hi || b.iv.may_be_pos_inf() {
                f64::INFINITY
            } else {
                a.iv.hi
            };
            AbsVal::scalar(Interval {
                lo,
                hi,
                may_be_nan: false,
                may_be_inf: b.iv.may_be_inf
                    || Interval::exceeds_f32(lo)
                    || Interval::exceeds_f32(hi),
            })
        }
        (_, AbsVal::Bool(a), AbsVal::Bool(b)) => {
            if a == b {
                AbsVal::Bool(*a)
            } else {
                AbsVal::Bool(AbsBool::Unknown)
            }
        }
        (Type::Vector(s, _), AbsVal::Aggregate(xs), AbsVal::Aggregate(ys))
            if xs.len() == ys.len() =>
        {
            let elem_ty = Type::Scalar(s);
            AbsVal::Aggregate(
                xs.iter()
                    .zip(ys)
                    .map(|(x, y)| widen_for_type(elem_ty, x, y, structs))
                    .collect(),
            )
        }
        (Type::Matrix(s, n), AbsVal::Aggregate(xs), AbsVal::Aggregate(ys))
            if xs.len() == ys.len() =>
        {
            let col_ty = Type::Vector(s, n);
            AbsVal::Aggregate(
                xs.iter()
                    .zip(ys)
                    .map(|(x, y)| widen_for_type(col_ty, x, y, structs))
                    .collect(),
            )
        }
        (Type::Struct(idx), AbsVal::Aggregate(xs), AbsVal::Aggregate(ys))
            if xs.len() == ys.len() =>
        {
            if let Some(def) = structs.get(idx as usize) {
                AbsVal::Aggregate(
                    def.fields
                        .iter()
                        .zip(xs.iter().zip(ys))
                        .map(|(f, (x, y))| widen_for_type(f.ty, x, y, structs))
                        .collect(),
                )
            } else {
                joined.clone()
            }
        }
        _ => joined.clone(),
    }
}

/// Conservative type-aware top element when fixed-point iteration exhausts its
/// step budget: integers remain within their exact hardware bit-width, while
/// floating-point scalars fall back to `Interval::top()`.
fn fallback_top_for_type(ty: Type, structs: &[StructDef]) -> AbsVal {
    match ty {
        Type::Bool => AbsVal::Bool(AbsBool::Unknown),
        Type::Int => AbsVal::scalar(Interval::i32_range()),
        Type::Long => AbsVal::scalar(Interval::i64_range()),
        Type::Float | Type::Double => AbsVal::scalar(Interval::top()),
        Type::Vector(s, n) => {
            let elem = fallback_top_for_type(Type::Scalar(s), structs);
            AbsVal::Aggregate(vec![elem; usize::from(n)])
        }
        Type::Matrix(s, n) => {
            let col = fallback_top_for_type(Type::Vector(s, n), structs);
            AbsVal::Aggregate(vec![col; usize::from(n)])
        }
        Type::Struct(idx) => {
            if let Some(def) = structs.get(idx as usize) {
                AbsVal::Aggregate(
                    def.fields
                        .iter()
                        .map(|f| fallback_top_for_type(f.ty, structs))
                        .collect(),
                )
            } else {
                AbsVal::scalar(Interval::top())
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct LaneAffine {
    /// Sound over-approximation of carried-independent reset values on paths
    /// that overwrite this lane without reading `Op::Carried`.
    reset: Option<Interval>,
    /// Sound over-approximation of additive deltas (`carried[lane] + d`) on
    /// paths that preserve or shift this lane.
    delta: Option<Interval>,
}

impl LaneAffine {
    fn join(self, other: Self) -> Self {
        let reset = match (self.reset, other.reset) {
            (Some(a), Some(b)) => Some(a.join(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let delta = match (self.delta, other.delta) {
            (Some(a), Some(b)) => Some(a.join(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        Self { reset, delta }
    }

    fn shift(self, offset: Interval) -> Option<Self> {
        if !offset.is_finite() {
            return None;
        }
        let reset = match self.reset {
            Some(r) => {
                let s = r.add(offset);
                if !s.is_finite() {
                    return None;
                }
                Some(s)
            }
            None => None,
        };
        let delta = match self.delta {
            Some(d) => {
                let s = d.add(offset);
                if !s.is_finite() {
                    return None;
                }
                Some(s)
            }
            None => None,
        };
        Some(Self { reset, delta })
    }
}

struct AdditiveCtx<'a> {
    body_env: &'a HashMap<ValueId, AbsVal>,
    block_ops: HashMap<ValueId, &'a Op>,
    carried_dep: HashSet<ValueId>,
    carried_lane: HashMap<ValueId, Vec<usize>>,
}

fn collect_loop_block_ops<'a>(
    block: &'a Block,
    block_ops: &mut HashMap<ValueId, &'a Op>,
    carried_dep: &mut HashSet<ValueId>,
    carried_lane: &mut HashMap<ValueId, Vec<usize>>,
) {
    for inst in &block.body {
        block_ops.insert(inst.id, &inst.op);
        match &inst.op {
            Op::Carried => {
                carried_dep.insert(inst.id);
                carried_lane.insert(inst.id, Vec::new());
            }
            Op::Extract(src, idx) => {
                if carried_dep.contains(src) {
                    carried_dep.insert(inst.id);
                }
                if let Some(path) = carried_lane.get(src) {
                    let mut next = path.clone();
                    next.push(*idx as usize);
                    carried_lane.insert(inst.id, next);
                }
            }
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                collect_loop_block_ops(then, block_ops, carried_dep, carried_lane);
                collect_loop_block_ops(otherwise, block_ops, carried_dep, carried_lane);
                if carried_dep.contains(condition)
                    || carried_dep.contains(&then.result)
                    || carried_dep.contains(&otherwise.result)
                {
                    carried_dep.insert(inst.id);
                }
            }
            other => {
                if op_depends_on_set(other, carried_dep) {
                    carried_dep.insert(inst.id);
                }
            }
        }
    }
}

/// Computes exact closed-form sound bounds for loop-carried scalar lanes whose
/// update on every control-flow path either resets to a carried-independent
/// value `r ∈ R`, preserves `carried[lane]`, or shifts `carried[lane] ± d`
/// where `d ∈ D` has zero transitive dependency on `Op::Carried`:
/// `base = init ⊔ R`, `bound = [base.lo + N * min(0, D.lo), base.hi + N * max(0, D.hi)]`.
/// Non-affine lanes are marked with `Interval::top()` so normal Tarski widening handles them.
fn extract_additive_loop_bounds(
    block: &Block,
    ty: Type,
    count: u32,
    init: &AbsVal,
    body_env: &HashMap<ValueId, AbsVal>,
    structs: &[StructDef],
) -> Option<AbsVal> {
    let mut ctx = AdditiveCtx {
        body_env,
        block_ops: HashMap::new(),
        carried_dep: HashSet::new(),
        carried_lane: HashMap::new(),
    };
    collect_loop_block_ops(
        block,
        &mut ctx.block_ops,
        &mut ctx.carried_dep,
        &mut ctx.carried_lane,
    );

    let mut any_additive = false;
    let out = build_additive_tree(
        block.result,
        ty,
        &mut Vec::new(),
        count,
        init,
        &ctx,
        structs,
        &mut any_additive,
    );
    if any_additive { Some(out) } else { None }
}

fn op_depends_on_set(op: &Op, dep: &HashSet<ValueId>) -> bool {
    match op {
        Op::Carried => true,
        Op::Unary(_, a) | Op::Extract(a, _) | Op::Emit(a) | Op::Exchange(a, _) => dep.contains(a),
        Op::Binary(_, a, b) | Op::Subscript(a, b) => dep.contains(a) || dep.contains(b),
        Op::At(_, a) | Op::AtLinear(_, a) => dep.contains(a),
        Op::AtFiltered { at, .. } => dep.contains(at),
        Op::Part { path, .. } => path
            .iter()
            .any(|s| matches!(s, crate::Step::Index(v) if dep.contains(v))),
        Op::Put(_, a, b) => dep.contains(a) || dep.contains(b),
        Op::Construct(xs) | Op::Call(_, xs) | Op::Intrinsic(_, xs) => {
            xs.iter().any(|x| dep.contains(x))
        }
        Op::If {
            condition,
            then,
            otherwise,
        } => {
            dep.contains(condition)
                || block_depends_on_set(then, dep)
                || block_depends_on_set(otherwise, dep)
        }
        Op::Match {
            scrutinee,
            arms,
            otherwise,
        } => {
            dep.contains(scrutinee)
                || block_depends_on_set(otherwise, dep)
                || arms.iter().any(|(_, b)| block_depends_on_set(b, dep))
        }
        Op::Loop {
            bound,
            init,
            until,
            body,
            ..
        } => {
            bound.is_some_and(|b| dep.contains(&b))
                || dep.contains(init)
                || until.as_ref().is_some_and(|u| block_depends_on_set(u, dep))
                || block_depends_on_set(body, dep)
        }
        Op::Each { body, .. } | Op::Lanes { body } => block_depends_on_set(body, dep),
        _ => false,
    }
}

fn block_depends_on_set(block: &Block, outer_dep: &HashSet<ValueId>) -> bool {
    let mut local = outer_dep.clone();
    for inst in &block.body {
        if op_depends_on_set(&inst.op, &local) {
            local.insert(inst.id);
        }
    }
    local.contains(&block.result)
}

fn eval_carried_indep_scalar(
    val_id: ValueId,
    extract_path: &[usize],
    ctx: &AdditiveCtx<'_>,
    depth: u32,
) -> Option<Interval> {
    if depth > 16 || ctx.carried_dep.contains(&val_id) {
        return None;
    }
    if let Some(mut v) = ctx.body_env.get(&val_id).cloned() {
        for &idx in extract_path {
            v = v.extract(idx);
        }
        let iv = v.as_interval();
        return iv.is_finite().then_some(iv);
    }
    match ctx.block_ops.get(&val_id).copied()? {
        Op::Const(v) => {
            let mut av = IntervalInterp::abs_const(v);
            for &idx in extract_path {
                av = av.extract(idx);
            }
            let iv = av.as_interval();
            iv.is_finite().then_some(iv)
        }
        Op::Construct(parts) if !extract_path.is_empty() => {
            let part = *parts.get(extract_path[0])?;
            eval_carried_indep_scalar(part, &extract_path[1..], ctx, depth + 1)
        }
        Op::Extract(src, idx) => {
            let mut next = Vec::with_capacity(extract_path.len() + 1);
            next.push(*idx as usize);
            next.extend_from_slice(extract_path);
            eval_carried_indep_scalar(*src, &next, ctx, depth + 1)
        }
        Op::Unary(UnaryOp::Neg, a) if extract_path.is_empty() => {
            let iv = eval_carried_indep_scalar(*a, &[], ctx, depth + 1)?.neg();
            iv.is_finite().then_some(iv)
        }
        Op::Binary(BinaryOp::Add, a, b) if extract_path.is_empty() => {
            let ia = eval_carried_indep_scalar(*a, &[], ctx, depth + 1)?;
            let ib = eval_carried_indep_scalar(*b, &[], ctx, depth + 1)?;
            let iv = ia.add(ib);
            iv.is_finite().then_some(iv)
        }
        Op::Binary(BinaryOp::Sub, a, b) if extract_path.is_empty() => {
            let ia = eval_carried_indep_scalar(*a, &[], ctx, depth + 1)?;
            let ib = eval_carried_indep_scalar(*b, &[], ctx, depth + 1)?;
            let iv = ia.sub(ib);
            iv.is_finite().then_some(iv)
        }
        Op::Binary(BinaryOp::Mul, a, b) if extract_path.is_empty() => {
            let ia = eval_carried_indep_scalar(*a, &[], ctx, depth + 1)?;
            let ib = eval_carried_indep_scalar(*b, &[], ctx, depth + 1)?;
            let iv = ia.mul(ib);
            iv.is_finite().then_some(iv)
        }
        Op::If {
            then, otherwise, ..
        } => {
            let ta = eval_carried_indep_scalar(then.result, extract_path, ctx, depth + 1)?;
            let tb = eval_carried_indep_scalar(otherwise.result, extract_path, ctx, depth + 1)?;
            let iv = ta.join(tb);
            iv.is_finite().then_some(iv)
        }
        _ => None,
    }
}

fn classify_lane_step(
    val_id: ValueId,
    extract_path: &[usize],
    target_lane: &[usize],
    ctx: &AdditiveCtx<'_>,
    depth: u32,
) -> Option<LaneAffine> {
    if depth > 24 {
        return None;
    }
    if let Some(prefix) = ctx.carried_lane.get(&val_id)
        && prefix.len() + extract_path.len() == target_lane.len()
        && target_lane[..prefix.len()] == prefix[..]
        && target_lane[prefix.len()..] == *extract_path
    {
        return Some(LaneAffine {
            reset: None,
            delta: Some(Interval::point(0.0)),
        });
    }
    if !ctx.carried_dep.contains(&val_id) {
        let iv = eval_carried_indep_scalar(val_id, extract_path, ctx, 0)?;
        return Some(LaneAffine {
            reset: Some(iv),
            delta: None,
        });
    }
    match ctx.block_ops.get(&val_id).copied()? {
        Op::Construct(parts) if !extract_path.is_empty() => {
            let part = *parts.get(extract_path[0])?;
            classify_lane_step(part, &extract_path[1..], target_lane, ctx, depth + 1)
        }
        Op::Extract(src, idx) => {
            let mut next = Vec::with_capacity(extract_path.len() + 1);
            next.push(*idx as usize);
            next.extend_from_slice(extract_path);
            classify_lane_step(*src, &next, target_lane, ctx, depth + 1)
        }
        Op::If {
            then, otherwise, ..
        } => {
            let a = classify_lane_step(then.result, extract_path, target_lane, ctx, depth + 1)?;
            let b =
                classify_lane_step(otherwise.result, extract_path, target_lane, ctx, depth + 1)?;
            Some(a.join(b))
        }
        Op::Binary(BinaryOp::Add, a, b) if extract_path.is_empty() => {
            if !ctx.carried_dep.contains(b) {
                let d = eval_carried_indep_scalar(*b, &[], ctx, 0)?;
                classify_lane_step(*a, &[], target_lane, ctx, depth + 1)?.shift(d)
            } else if !ctx.carried_dep.contains(a) {
                let d = eval_carried_indep_scalar(*a, &[], ctx, 0)?;
                classify_lane_step(*b, &[], target_lane, ctx, depth + 1)?.shift(d)
            } else {
                None
            }
        }
        Op::Binary(BinaryOp::Sub, a, b) if extract_path.is_empty() => {
            if !ctx.carried_dep.contains(b) {
                let d = eval_carried_indep_scalar(*b, &[], ctx, 0)?;
                classify_lane_step(*a, &[], target_lane, ctx, depth + 1)?.shift(d.neg())
            } else {
                None
            }
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_additive_tree(
    result_id: ValueId,
    ty: Type,
    path: &mut Vec<usize>,
    count: u32,
    init: &AbsVal,
    ctx: &AdditiveCtx<'_>,
    structs: &[StructDef],
    any_additive: &mut bool,
) -> AbsVal {
    match (ty, init) {
        (Type::Vector(s, n), AbsVal::Aggregate(init_parts))
            if init_parts.len() == usize::from(n) =>
        {
            let elem_ty = Type::Scalar(s);
            let mut out = Vec::with_capacity(init_parts.len());
            for (i, init_p) in init_parts.iter().enumerate() {
                path.push(i);
                out.push(build_additive_tree(
                    result_id,
                    elem_ty,
                    path,
                    count,
                    init_p,
                    ctx,
                    structs,
                    any_additive,
                ));
                path.pop();
            }
            AbsVal::Aggregate(out)
        }
        (Type::Struct(idx), AbsVal::Aggregate(init_parts)) => {
            if let Some(def) = structs.get(idx as usize)
                && def.fields.len() == init_parts.len()
            {
                let mut out = Vec::with_capacity(init_parts.len());
                for (i, (field, init_p)) in def.fields.iter().zip(init_parts).enumerate() {
                    path.push(i);
                    out.push(build_additive_tree(
                        result_id,
                        field.ty,
                        path,
                        count,
                        init_p,
                        ctx,
                        structs,
                        any_additive,
                    ));
                    path.pop();
                }
                return AbsVal::Aggregate(out);
            }
            AbsVal::scalar(Interval::top())
        }
        (Type::Float | Type::Double | Type::Int | Type::Long, AbsVal::Scalar(init_s)) => {
            if init_s.iv.is_finite()
                && let Some(affine) = classify_lane_step(result_id, path, path, ctx, 0)
            {
                let base = match affine.reset {
                    Some(r) if r.is_finite() => init_s.iv.join(r),
                    Some(_) => return AbsVal::scalar(Interval::top()),
                    None => init_s.iv,
                };
                let d = match affine.delta {
                    Some(d) if d.is_finite() => d,
                    Some(_) => return AbsVal::scalar(Interval::top()),
                    None => Interval::point(0.0),
                };
                let n = f64::from(count);
                let lo = base.lo + (d.lo * n).min(0.0);
                let hi = base.hi + (d.hi * n).max(0.0);
                let raw = Interval {
                    lo,
                    hi,
                    may_be_nan: false,
                    may_be_inf: Interval::exceeds_f32(lo) || Interval::exceeds_f32(hi),
                };
                let iv = match ty {
                    Type::Int => raw.clamp_i32(),
                    Type::Long => raw.clamp_i64(),
                    _ => raw,
                };
                *any_additive = true;
                return AbsVal::scalar(iv);
            }
            AbsVal::scalar(Interval::top())
        }
        (Type::Vector(_, n), _) => {
            AbsVal::Aggregate(vec![AbsVal::scalar(Interval::top()); usize::from(n)])
        }
        _ => AbsVal::scalar(Interval::top()),
    }
}

/// Replaces scalar lanes where an exact closed-form additive bound was proved
/// (`!may_be_nan`), leaving all non-additive lanes (`top()`) untouched.
fn apply_additive_bounds(cur: &AbsVal, add_b: &AbsVal) -> AbsVal {
    match (cur, add_b) {
        (AbsVal::Scalar(_), AbsVal::Scalar(b)) if !b.iv.may_be_nan => AbsVal::Scalar(*b),
        (AbsVal::Aggregate(xs), AbsVal::Aggregate(ys)) if xs.len() == ys.len() => {
            AbsVal::Aggregate(
                xs.iter()
                    .zip(ys)
                    .map(|(x, y)| apply_additive_bounds(x, y))
                    .collect(),
            )
        }
        _ => cur.clone(),
    }
}

fn intervals_equal(a: &AbsVal, b: &AbsVal) -> bool {
    let fa = a.flatten_intervals();
    let fb = b.flatten_intervals();
    fa.len() == fb.len()
        && fa.iter().zip(&fb).all(|(x, y)| {
            x.lo.to_bits() == y.lo.to_bits()
                && x.hi.to_bits() == y.hi.to_bits()
                && x.may_be_nan == y.may_be_nan
                && x.may_be_inf == y.may_be_inf
        })
}

// ── Symbolic Invariant Parser & Conservation Prover ────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RelOp {
    Eq,
    Ge,
    Le,
    Gt,
    Lt,
}

#[derive(Clone, Debug)]
enum InvExpr {
    Num(f64),
    Ref(Vec<String>),
    Neg(Box<InvExpr>),
    Bin(BinaryOp, Box<InvExpr>, Box<InvExpr>),
    Call(String, Vec<InvExpr>),
}

#[derive(Clone, Debug)]
struct ParsedInvariant {
    rel: RelOp,
    lhs: InvExpr,
    rhs: InvExpr,
}

fn prove_invariant(
    module: &Module,
    output_abs: &[AbsVal],
    assumptions: &ProofAssumptions,
    text: &str,
    limits: SaturateLimits,
) -> ProofVerdict {
    let parsed = match parse_invariant(text) {
        Ok(p) => p,
        Err(msg) => {
            return ProofVerdict::Unknown {
                reason: format!("invalid invariant syntax: {msg}"),
            };
        }
    };

    match parsed.rel {
        RelOp::Eq => {
            let mut eg = EGraph::new();
            let lifted = lift_function(
                &mut eg,
                &module.entry,
                &module.structs,
                &module.manifest.inputs,
                None,
                0,
            );
            let lhs = match lower_inv_to_egraph(&mut eg, module, &lifted.results, &parsed.lhs) {
                Ok(id) => id,
                Err(msg) => return ProofVerdict::Unknown { reason: msg },
            };
            let rhs = match lower_inv_to_egraph(&mut eg, module, &lifted.results, &parsed.rhs) {
                Ok(id) => id,
                Err(msg) => return ProofVerdict::Unknown { reason: msg },
            };
            let rep = saturate_until(&mut eg, RewriteMode::Algebraic, limits, |g| {
                g.equiv(lhs, rhs)
            });
            if eg.equiv(lhs, rhs) {
                ProofVerdict::Proved {
                    rules_used: rep.rules_fired.iter().map(|s| (*s).to_owned()).collect(),
                    iterations: rep.iterations,
                    eclasses: rep.eclasses,
                }
            } else if let Some(reason) =
                probe_disagreement(&eg, &module.structs, &module.structs, lhs, rhs)
            {
                ProofVerdict::Disproved { reason }
            } else {
                ProofVerdict::Unknown {
                    reason: format!(
                        "equality did not unify within {} iterations ({} e-classes)",
                        rep.iterations, rep.eclasses
                    ),
                }
            }
        }
        RelOp::Ge | RelOp::Le | RelOp::Gt | RelOp::Lt => {
            // Evaluate interval bounds of both sides using our sound abstract outputs!
            let interp = IntervalInterp::new(module, assumptions);
            let li = match eval_inv_interval(&interp, module, output_abs, &parsed.lhs) {
                Ok(iv) => iv,
                Err(msg) => return ProofVerdict::Unknown { reason: msg },
            };
            let ri = match eval_inv_interval(&interp, module, output_abs, &parsed.rhs) {
                Ok(iv) => iv,
                Err(msg) => return ProofVerdict::Unknown { reason: msg },
            };
            let diff = li.sub(ri);
            if diff.is_finite() {
                let holds = match parsed.rel {
                    RelOp::Ge => diff.lo >= 0.0,
                    RelOp::Gt => diff.lo > 0.0,
                    RelOp::Le => diff.hi <= 0.0,
                    RelOp::Lt => diff.hi < 0.0,
                    RelOp::Eq => unreachable!(),
                };
                if holds {
                    return ProofVerdict::Proved {
                        rules_used: vec!["interval_inequality_bound".to_owned()],
                        iterations: 1,
                        eclasses: 2,
                    };
                }
                let impossible = match parsed.rel {
                    RelOp::Ge => diff.hi < 0.0,
                    RelOp::Gt => diff.hi <= 0.0,
                    RelOp::Le => diff.lo > 0.0,
                    RelOp::Lt => diff.lo >= 0.0,
                    RelOp::Eq => unreachable!(),
                };
                if impossible {
                    return ProofVerdict::Disproved {
                        reason: format!(
                            "proven difference interval [{}, {}] violates `{text}`",
                            diff.lo, diff.hi
                        ),
                    };
                }
            }
            // Fallback: try E-Graph symbolic simplification of `lhs - rhs`!
            // This catches exact identities like `sin(x)^2 + cos(x)^2 >= 1.0`
            // or `out.a + out.b >= in.a + in.b` where interval subtraction loses correlation.
            let mut eg = EGraph::new();
            let lifted = lift_function(
                &mut eg,
                &module.entry,
                &module.structs,
                &module.manifest.inputs,
                None,
                0,
            );
            if let (Ok(lhs), Ok(rhs)) = (
                lower_inv_to_egraph(&mut eg, module, &lifted.results, &parsed.lhs),
                lower_inv_to_egraph(&mut eg, module, &lifted.results, &parsed.rhs),
            ) {
                let ta = eg.class(lhs).ty;
                let tb = eg.class(rhs).ty;
                let (lhs, rhs) = coerce_inv_pair(&mut eg, lhs, ta, rhs, tb);
                if let Some(sub_ty) = BinaryOp::Sub.result_type(eg.class(lhs).ty, eg.class(rhs).ty)
                {
                    let sub_id = eg.add(sub_ty, ENode::Binary(BinaryOp::Sub, lhs, rhs));
                    let rep = saturate_until(&mut eg, RewriteMode::Algebraic, limits, |g| {
                        g.equiv(lhs, rhs) || g.class(sub_id).constant.is_some()
                    });
                    let const_diff = if eg.equiv(lhs, rhs) {
                        Some(0.0)
                    } else {
                        eg.class(sub_id).constant.and_then(|c| match c {
                            ConstVal::Float(b) => Some(f64::from(f32::from_bits(b))),
                            ConstVal::Double(b) => Some(f64::from_bits(b)),
                            ConstVal::Int(i) => Some(f64::from(i)),
                            ConstVal::Long(i) => Some(i as f64),
                            ConstVal::Bool(_) => None,
                        })
                    };
                    if let Some(d) = const_diff
                        && d.is_finite()
                    {
                        let holds = match parsed.rel {
                            RelOp::Ge => d >= 0.0,
                            RelOp::Gt => d > 0.0,
                            RelOp::Le => d <= 0.0,
                            RelOp::Lt => d < 0.0,
                            RelOp::Eq => unreachable!(),
                        };
                        if holds {
                            let mut rules: Vec<String> =
                                rep.rules_fired.iter().map(|s| (*s).to_owned()).collect();
                            rules.push("egraph_symbolic_difference".to_owned());
                            return ProofVerdict::Proved {
                                rules_used: rules,
                                iterations: rep.iterations,
                                eclasses: rep.eclasses,
                            };
                        } else {
                            return ProofVerdict::Disproved {
                                reason: format!(
                                    "symbolic difference simplified identically to {d}, violating `{text}`"
                                ),
                            };
                        }
                    }
                }
            }
            ProofVerdict::Unknown {
                reason: format!(
                    "proven difference interval [{}, {}] does not strictly decide `{text}`",
                    diff.lo, diff.hi
                ),
            }
        }
    }
}

fn resolve_path_egraph(
    eg: &mut EGraph,
    module: &Module,
    results: &[Id],
    parts: &[String],
) -> Result<Id, String> {
    if parts.is_empty() {
        return Err("empty identifier in invariant".into());
    }
    let head = parts[0].as_str();
    let tail = &parts[1..];

    // 1. `out` / `out.<field>` or explicit output port name.
    if head == "out" && results.len() == 1 {
        let base_ty = module.manifest.outputs[0].ty.element;
        return project_egraph(eg, &module.structs, results[0], base_ty, tail);
    }
    if let Some((idx, port)) = module
        .manifest
        .outputs
        .iter()
        .enumerate()
        .find(|(_, p)| p.name == head)
    {
        return project_egraph(eg, &module.structs, results[idx], port.ty.element, tail);
    }
    // 2. `in` / `in.<field>` or explicit input port name.
    if head == "in" && module.manifest.inputs.len() == 1 {
        let base_ty = module.manifest.inputs[0].ty.element;
        let base = eg.add(base_ty, ENode::Sample(0));
        return project_egraph(eg, &module.structs, base, base_ty, tail);
    }
    if let Some((idx, port)) = module
        .manifest
        .inputs
        .iter()
        .enumerate()
        .find(|(_, p)| p.name == head)
    {
        let base = eg.add(port.ty.element, ENode::Sample(idx as u32));
        return project_egraph(eg, &module.structs, base, port.ty.element, tail);
    }
    // 3. `param.<name>` or direct param name.
    if head == "param"
        && !tail.is_empty()
        && let Some((idx, param)) = module
            .manifest
            .params
            .iter()
            .enumerate()
            .find(|(_, p)| p.name == tail[0])
    {
        let base = eg.add(param.ty, ENode::Param(idx as u32));
        return project_egraph(eg, &module.structs, base, param.ty, &tail[1..]);
    }
    if let Some((idx, param)) = module
        .manifest
        .params
        .iter()
        .enumerate()
        .find(|(_, p)| p.name == head)
    {
        let base = eg.add(param.ty, ENode::Param(idx as u32));
        return project_egraph(eg, &module.structs, base, param.ty, tail);
    }

    Err(format!("unknown symbol `{}` in invariant", parts.join(".")))
}

fn project_egraph(
    eg: &mut EGraph,
    structs: &[StructDef],
    mut cur: Id,
    mut ty: Type,
    tail: &[String],
) -> Result<Id, String> {
    for seg in tail {
        let (idx, next_ty) = field_index_and_type(structs, ty, seg)?;
        cur = eg.add(next_ty, ENode::Extract(cur, idx));
        ty = next_ty;
    }
    Ok(cur)
}

fn field_index_and_type(structs: &[StructDef], ty: Type, seg: &str) -> Result<(u32, Type), String> {
    match ty {
        Type::Struct(sidx) => {
            let def = structs
                .get(sidx as usize)
                .ok_or_else(|| format!("undefined struct {sidx}"))?;
            if let Some((i, field)) = def.fields.iter().enumerate().find(|(_, f)| f.name == seg) {
                return Ok((i as u32, field.ty));
            }
            if let Ok(i) = seg.parse::<usize>()
                && let Some(field) = def.fields.get(i)
            {
                return Ok((i as u32, field.ty));
            }
            Err(format!("struct `{}` has no field `{seg}`", def.name))
        }
        Type::Vector(s, n) => {
            let idx = match seg {
                "x" | "r" | "0" => 0,
                "y" | "g" | "1" => 1,
                "z" | "b" | "2" => 2,
                "w" | "a" | "3" => 3,
                _ => return Err(format!("invalid vector component `{seg}`")),
            };
            if idx >= u32::from(n) {
                return Err(format!("component `{seg}` out of range for {ty}"));
            }
            Ok((idx, Type::Scalar(s)))
        }
        _ => Err(format!("cannot index scalar type {ty} with `.{seg}`")),
    }
}

fn lower_inv_to_egraph(
    eg: &mut EGraph,
    module: &Module,
    results: &[Id],
    expr: &InvExpr,
) -> Result<Id, String> {
    match expr {
        InvExpr::Num(v) => Ok(eg.add(
            Type::Float,
            ENode::Const(ConstVal::Float((*v as f32).to_bits())),
        )),
        InvExpr::Ref(parts) => resolve_path_egraph(eg, module, results, parts),
        InvExpr::Neg(inner) => {
            let id = lower_inv_to_egraph(eg, module, results, inner)?;
            let ty = eg.class(id).ty;
            Ok(eg.add(ty, ENode::Unary(UnaryOp::Neg, id)))
        }
        InvExpr::Bin(op, a, b) => {
            let ea = lower_inv_to_egraph(eg, module, results, a)?;
            let eb = lower_inv_to_egraph(eg, module, results, b)?;
            let ta = eg.class(ea).ty;
            let tb = eg.class(eb).ty;
            // Coerce scalar float literal to match Int/Double sibling when needed!
            let (ea, eb) = coerce_inv_pair(eg, ea, ta, eb, tb);
            let res_ty = op
                .result_type(eg.class(ea).ty, eg.class(eb).ty)
                .ok_or_else(|| {
                    format!(
                        "type mismatch in invariant `{}` between {} and {}",
                        op.symbol(),
                        eg.class(ea).ty,
                        eg.class(eb).ty
                    )
                })?;
            Ok(eg.add(res_ty, ENode::Binary(*op, ea, eb)))
        }
        InvExpr::Call(name, args) => {
            let mut eargs = Vec::with_capacity(args.len());
            for a in args {
                eargs.push(lower_inv_to_egraph(eg, module, results, a)?);
            }
            let intr = Intrinsic::from_name(name)
                .ok_or_else(|| format!("unknown function `{name}` in invariant"))?;
            let arg_tys: Vec<Type> = eargs.iter().map(|&id| eg.class(id).ty).collect();
            let res_ty = intr
                .result_type(&arg_tys)
                .ok_or_else(|| format!("bad arguments to `{name}` in invariant"))?;
            Ok(eg.add(res_ty, ENode::Intrinsic(intr, eargs)))
        }
    }
}

fn coerce_inv_pair(eg: &mut EGraph, ea: Id, ta: Type, eb: Id, tb: Type) -> (Id, Id) {
    if ta == tb {
        return (ea, eb);
    }
    if let Some(ConstVal::Float(bits)) = eg.class(ea).constant {
        let v = f32::from_bits(bits);
        if tb == Type::Int && v.fract() == 0.0 {
            return (eg.add(Type::Int, ENode::Const(ConstVal::Int(v as i32))), eb);
        }
        if tb == Type::Double {
            return (
                eg.add(
                    Type::Double,
                    ENode::Const(ConstVal::Double(f64::from(v).to_bits())),
                ),
                eb,
            );
        }
    }
    if let Some(ConstVal::Float(bits)) = eg.class(eb).constant {
        let v = f32::from_bits(bits);
        if ta == Type::Int && v.fract() == 0.0 {
            return (ea, eg.add(Type::Int, ENode::Const(ConstVal::Int(v as i32))));
        }
        if ta == Type::Double {
            return (
                ea,
                eg.add(
                    Type::Double,
                    ENode::Const(ConstVal::Double(f64::from(v).to_bits())),
                ),
            );
        }
    }
    (ea, eb)
}

fn eval_inv_interval(
    interp: &IntervalInterp<'_>,
    module: &Module,
    output_abs: &[AbsVal],
    expr: &InvExpr,
) -> Result<Interval, String> {
    match expr {
        InvExpr::Num(v) => Ok(Interval::point(*v)),
        InvExpr::Ref(parts) => resolve_path_interval(interp, module, output_abs, parts),
        InvExpr::Neg(a) => Ok(eval_inv_interval(interp, module, output_abs, a)?.neg()),
        InvExpr::Bin(op, a, b) => {
            let ia = eval_inv_interval(interp, module, output_abs, a)?;
            let ib = eval_inv_interval(interp, module, output_abs, b)?;
            Ok(match op {
                BinaryOp::Add => ia.add(ib),
                BinaryOp::Sub => ia.sub(ib),
                BinaryOp::Mul => ia.mul(ib),
                BinaryOp::Div => ia.div(ib).0,
                _ => Interval::top(),
            })
        }
        InvExpr::Call(name, args) => {
            let mut ivs = Vec::with_capacity(args.len());
            for a in args {
                ivs.push(eval_inv_interval(interp, module, output_abs, a)?);
            }
            Ok(match (name.as_str(), ivs.as_slice()) {
                ("abs", [x]) => x.abs(),
                ("min", [a, b]) => a.min(*b),
                ("max", [a, b]) => a.max(*b),
                ("sin" | "cos", [x]) if x.is_finite() => Interval::range(-1.0, 1.0),
                ("sqrt", [x]) if x.is_finite() && x.lo >= 0.0 => {
                    Interval::range(x.lo.sqrt(), x.hi.sqrt())
                }
                _ => Interval::top(),
            })
        }
    }
}

fn resolve_path_interval(
    interp: &IntervalInterp<'_>,
    module: &Module,
    output_abs: &[AbsVal],
    parts: &[String],
) -> Result<Interval, String> {
    if parts.is_empty() {
        return Err("empty identifier in invariant".into());
    }
    let head = parts[0].as_str();
    let tail = &parts[1..];
    let project = |mut cur: AbsVal, mut ty: Type| -> Result<Interval, String> {
        for seg in tail {
            let (idx, next_ty) = field_index_and_type(&module.structs, ty, seg)?;
            cur = cur.extract(idx as usize);
            ty = next_ty;
        }
        Ok(cur.as_interval())
    };
    if head == "out" && output_abs.len() == 1 {
        return project(output_abs[0].clone(), module.manifest.outputs[0].ty.element);
    }
    if let Some((idx, port)) = module
        .manifest
        .outputs
        .iter()
        .enumerate()
        .find(|(_, p)| p.name == head)
    {
        return project(output_abs[idx].clone(), port.ty.element);
    }
    if head == "in" && module.manifest.inputs.len() == 1 {
        return project(interp.input_abs(0), module.manifest.inputs[0].ty.element);
    }
    if let Some((idx, port)) = module
        .manifest
        .inputs
        .iter()
        .enumerate()
        .find(|(_, p)| p.name == head)
    {
        return project(interp.input_abs(idx as u32), port.ty.element);
    }
    if head == "param"
        && !tail.is_empty()
        && let Some((idx, param)) = module
            .manifest
            .params
            .iter()
            .enumerate()
            .find(|(_, p)| p.name == tail[0])
    {
        let mut cur = interp.param_abs(idx as u32);
        let mut ty = param.ty;
        for seg in &tail[1..] {
            let (i, nty) = field_index_and_type(&module.structs, ty, seg)?;
            cur = cur.extract(i as usize);
            ty = nty;
        }
        return Ok(cur.as_interval());
    }
    if let Some((idx, param)) = module
        .manifest
        .params
        .iter()
        .enumerate()
        .find(|(_, p)| p.name == head)
    {
        return project(interp.param_abs(idx as u32), param.ty);
    }
    Err(format!("unknown symbol `{}` in invariant", parts.join(".")))
}

// ── Minimal Recursive-Descent Invariant Parser ─────────────────────────────

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Dot,
    Comma,
    LParen,
    RParen,
    EqEq,
    Ge,
    Le,
    Gt,
    Lt,
}

fn tokenize_inv(s: &str) -> Result<Vec<Tok>, String> {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                out.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            b'.' => {
                out.push(Tok::Dot);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b'=' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Tok::EqEq);
                i += 2;
            }
            b'>' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Tok::Ge);
                i += 2;
            }
            b'<' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Tok::Le);
                i += 2;
            }
            b'>' => {
                out.push(Tok::Gt);
                i += 1;
            }
            b'<' => {
                out.push(Tok::Lt);
                i += 1;
            }
            b'0'..=b'9' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    // Stop before `.field` if previous token was `.`!
                    if bytes[i] == b'.' && out.last() == Some(&Tok::Dot) {
                        break;
                    }
                    i += 1;
                }
                let text = &s[start..i];
                let val = text
                    .parse::<f64>()
                    .map_err(|_| format!("invalid number `{text}`"))?;
                out.push(Tok::Num(val));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(Tok::Ident(s[start..i].to_owned()));
            }
            other => return Err(format!("unexpected character `{}`", other as char)),
        }
    }
    Ok(out)
}

struct InvParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl InvParser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn parse_expr(&mut self) -> Result<InvExpr, String> {
        let mut lhs = self.parse_term()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Tok::Plus => BinaryOp::Add,
                Tok::Minus => BinaryOp::Sub,
                _ => break,
            };
            self.next();
            let rhs = self.parse_term()?;
            lhs = InvExpr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<InvExpr, String> {
        let mut lhs = self.parse_unary()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Tok::Star => BinaryOp::Mul,
                Tok::Slash => BinaryOp::Div,
                _ => break,
            };
            self.next();
            let rhs = self.parse_unary()?;
            lhs = InvExpr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<InvExpr, String> {
        if self.peek() == Some(&Tok::Minus) {
            self.next();
            let inner = self.parse_unary()?;
            return Ok(InvExpr::Neg(Box::new(inner)));
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<InvExpr, String> {
        match self.next() {
            Some(Tok::Num(v)) => Ok(InvExpr::Num(v)),
            Some(Tok::LParen) => {
                let inner = self.parse_expr()?;
                if self.next() != Some(Tok::RParen) {
                    return Err("expected `)`".into());
                }
                Ok(inner)
            }
            Some(Tok::Ident(name)) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.next();
                    let mut args = Vec::new();
                    if self.peek() != Some(&Tok::RParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if self.peek() == Some(&Tok::Comma) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if self.next() != Some(Tok::RParen) {
                        return Err(format!("expected `)` after call `{name}(...)`"));
                    }
                    return Ok(InvExpr::Call(name, args));
                }
                let mut parts = vec![name];
                while self.peek() == Some(&Tok::Dot) {
                    self.next();
                    match self.next() {
                        Some(Tok::Ident(seg)) => parts.push(seg),
                        Some(Tok::Num(v)) if v >= 0.0 && v.fract() == 0.0 => {
                            parts.push((v as u32).to_string());
                        }
                        other => {
                            return Err(format!("expected field name after `.`, got {other:?}"));
                        }
                    }
                }
                Ok(InvExpr::Ref(parts))
            }
            other => Err(format!("expected expression, got {other:?}")),
        }
    }
}

fn parse_invariant(s: &str) -> Result<ParsedInvariant, String> {
    let toks = tokenize_inv(s)?;
    let mut p = InvParser { toks, pos: 0 };
    let lhs = p.parse_expr()?;
    let rel = match p.next() {
        Some(Tok::EqEq) => RelOp::Eq,
        Some(Tok::Ge) => RelOp::Ge,
        Some(Tok::Le) => RelOp::Le,
        Some(Tok::Gt) => RelOp::Gt,
        Some(Tok::Lt) => RelOp::Lt,
        other => {
            return Err(format!(
                "expected `==`, `>=`, `<=`, `>`, or `<`, got {other:?}"
            ));
        }
    };
    let rhs = p.parse_expr()?;
    if p.peek().is_some() {
        return Err("unexpected trailing tokens in invariant".into());
    }
    Ok(ParsedInvariant { rel, lhs, rhs })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Capabilities, Capability, DEFAULT_BUDGET, Field, KernelId, Manifest, Mode, Param, Port,
        PortType, Scalar, Schema, Shape, validate,
    };

    #[test]
    fn proves_currency_conservation_and_catches_money_duplication_bug() {
        // Ledger transfer kernel:
        //   struct Ledger { alice: Float; bob: Float; }
        //   clean:   Ledger { alice: in.alice - amt, bob: in.bob + amt }  -> PROVED: out.alice + out.bob == in.alice + in.bob!
        //   exploit: Ledger { alice: in.alice - amt, bob: in.bob + amt + 1.0 } -> DISPROVED with counterexample!
        let make_ledger = |exploit: bool| -> Validated {
            let mut requires = Capabilities::default();
            requires.insert(Capability::FieldRead);
            requires.insert(Capability::FieldWrite);
            let ledger_struct = StructDef::record(
                "Ledger",
                vec![
                    Field {
                        name: "alice".into(),
                        ty: Type::Float,
                    },
                    Field {
                        name: "bob".into(),
                        ty: Type::Float,
                    },
                ],
            );
            let schema = Schema::new(vec![Scalar::Float, Scalar::Float]);
            let mut body = vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Struct(0),
                    op: Op::Sample(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(0), 0),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(0), 1),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Sub, ValueId(2), ValueId(1)),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Add, ValueId(3), ValueId(1)),
                },
            ];
            let bob_id = if exploit {
                body.push(Instruction {
                    id: ValueId(6),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                });
                body.push(Instruction {
                    id: ValueId(7),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Add, ValueId(5), ValueId(6)),
                });
                ValueId(7)
            } else {
                ValueId(5)
            };
            let out_id = ValueId(body.len() as u32);
            body.push(Instruction {
                id: out_id,
                ty: Type::Struct(0),
                op: Op::Construct(vec![ValueId(4), bob_id]),
            });
            validate(Module {
                manifest: Manifest {
                    id: "econ.transfer@1".parse::<KernelId>().unwrap(),
                    mode: Mode::Map,
                    requires,
                    inputs: vec![Port {
                        name: "ledger".into(),
                        ty: PortType {
                            element: Type::Struct(0),
                            shape: Shape::Rows,
                            schema: schema.clone(),
                        },
                    }],
                    params: vec![Param {
                        name: "amt".into(),
                        ty: Type::Float,
                        default: Value::Float(10.0),
                    }],
                    outputs: vec![Port {
                        name: "next".into(),
                        ty: PortType {
                            element: Type::Struct(0),
                            shape: Shape::Rows,
                            schema,
                        },
                    }],
                    memories: vec![],
                    budget: DEFAULT_BUDGET,
                },
                structs: vec![ledger_struct],
                functions: vec![],
                entry: Function {
                    name: "entry".into(),
                    args: vec![],
                    body,
                    results: vec![out_id],
                    bindings: vec![],
                },
                merge: None,
                init: None,
            })
            .unwrap()
        };

        let inv = vec!["next.alice + next.bob == ledger.alice + ledger.bob".to_owned()];
        let clean_cert = prove_module(
            &make_ledger(false),
            &ProofAssumptions::default(),
            &inv,
            SaturateLimits::default(),
        );
        assert!(clean_cert.no_div_zero.is_proved());
        assert!(clean_cert.finite_output.is_proved());
        assert!(
            clean_cert.invariants[0].verdict.is_proved(),
            "clean ledger must prove exact currency conservation: {clean_cert:?}"
        );

        let exploit_cert = prove_module(
            &make_ledger(true),
            &ProofAssumptions::default(),
            &inv,
            SaturateLimits::default(),
        );
        assert!(
            exploit_cert.invariants[0].verdict.is_disproved(),
            "money-duplication exploit must be disproved with counterexample: {exploit_cert:?}"
        );
    }

    #[test]
    fn path_sensitive_if_proves_div_zero_freedom_and_tight_output_range() {
        // if x > 0.5 { clamp(1.0 / x, 0.0, 2.0) } else { 0.0 }
        let mut requires = Capabilities::default();
        requires.insert(Capability::FieldWrite);
        let module = validate(Module {
            manifest: Manifest {
                id: "safe.recip@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires,
                inputs: vec![],
                params: vec![Param {
                    name: "x".into(),
                    ty: Type::Float,
                    default: Value::Float(1.0),
                }],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.5)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Bool,
                        op: Op::Binary(BinaryOp::Greater, ValueId(0), ValueId(1)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::If {
                            condition: ValueId(2),
                            then: Block {
                                body: vec![
                                    Instruction {
                                        id: ValueId(4),
                                        ty: Type::Float,
                                        op: Op::Const(Value::Float(1.0)),
                                    },
                                    Instruction {
                                        id: ValueId(5),
                                        ty: Type::Float,
                                        op: Op::Binary(BinaryOp::Div, ValueId(4), ValueId(0)),
                                    },
                                    Instruction {
                                        id: ValueId(6),
                                        ty: Type::Float,
                                        op: Op::Const(Value::Float(0.0)),
                                    },
                                    Instruction {
                                        id: ValueId(7),
                                        ty: Type::Float,
                                        op: Op::Const(Value::Float(2.0)),
                                    },
                                    Instruction {
                                        id: ValueId(8),
                                        ty: Type::Float,
                                        op: Op::Intrinsic(
                                            Intrinsic::Clamp,
                                            vec![ValueId(5), ValueId(6), ValueId(7)],
                                        ),
                                    },
                                ],
                                result: ValueId(8),
                            },
                            otherwise: Block {
                                body: vec![Instruction {
                                    id: ValueId(9),
                                    ty: Type::Float,
                                    op: Op::Const(Value::Float(0.0)),
                                }],
                                result: ValueId(9),
                            },
                        },
                    },
                ],
                results: vec![ValueId(3)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();

        let invs = vec!["out >= 0.0".to_owned(), "out <= 2.0".to_owned()];
        let cert = prove_module(
            &module,
            &ProofAssumptions::default(),
            &invs,
            SaturateLimits::default(),
        );
        assert!(cert.no_div_zero.is_proved(), "{cert:?}");
        assert!(cert.finite_output.is_proved(), "{cert:?}");
        assert!(cert.invariants[0].verdict.is_proved(), "{cert:?}");
        assert!(cert.invariants[1].verdict.is_proved(), "{cert:?}");
        let iv = cert.output_bounds[0].scalars[0].interval;
        assert!(iv.lo >= 0.0 && iv.hi <= 2.0, "expected [0, 2], got {iv:?}");
    }

    #[test]
    fn proves_2d_momentum_conservation_and_pythagorean_inequality() {
        // Elastic impulse exchange between two 2D particles:
        //   next.p1 = state.p1 - impulse
        //   next.p2 = state.p2 + impulse
        //   Proves BOTH x and y total momentum conservation:
        //     next.p1.x + next.p2.x == state.p1.x + state.p2.x
        //     next.p1.y + next.p2.y == state.p1.y + state.p2.y
        let mut requires = Capabilities::default();
        requires.insert(Capability::FieldRead);
        requires.insert(Capability::FieldWrite);
        let pair_struct = StructDef::record(
            "Pair",
            vec![
                Field {
                    name: "p1".into(),
                    ty: Type::Vec2,
                },
                Field {
                    name: "p2".into(),
                    ty: Type::Vec2,
                },
            ],
        );
        let schema = Schema::new(vec![
            Scalar::Float,
            Scalar::Float,
            Scalar::Float,
            Scalar::Float,
        ]);
        let module = validate(Module {
            manifest: Manifest {
                id: "phys.impulse@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires,
                inputs: vec![Port {
                    name: "state".into(),
                    ty: PortType {
                        element: Type::Struct(0),
                        shape: Shape::Rows,
                        schema: schema.clone(),
                    },
                }],
                params: vec![Param {
                    name: "impulse".into(),
                    ty: Type::Vec2,
                    default: Value::Vec2([1.0, -0.5]),
                }],
                outputs: vec![Port {
                    name: "next".into(),
                    ty: PortType {
                        element: Type::Struct(0),
                        shape: Shape::Rows,
                        schema,
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![pair_struct],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Struct(0),
                        op: Op::Sample(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Vec2,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Vec2,
                        op: Op::Extract(ValueId(0), 0),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Vec2,
                        op: Op::Extract(ValueId(0), 1),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Vec2,
                        op: Op::Binary(BinaryOp::Sub, ValueId(2), ValueId(1)),
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: Type::Vec2,
                        op: Op::Binary(BinaryOp::Add, ValueId(3), ValueId(1)),
                    },
                    Instruction {
                        id: ValueId(6),
                        ty: Type::Struct(0),
                        op: Op::Construct(vec![ValueId(4), ValueId(5)]),
                    },
                ],
                results: vec![ValueId(6)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();

        let invs = vec![
            "next.p1.x + next.p2.x == state.p1.x + state.p2.x".to_owned(),
            "next.p1.y + next.p2.y == state.p1.y + state.p2.y".to_owned(),
        ];
        let cert = prove_module(
            &module,
            &ProofAssumptions::default(),
            &invs,
            SaturateLimits::default(),
        );
        assert!(cert.invariants[0].verdict.is_proved(), "{cert:?}");
        assert!(cert.invariants[1].verdict.is_proved(), "{cert:?}");
    }

    #[test]
    fn encoding_bounds_and_square_prove_pbr_and_lorentzian_safety_with_zero_assumptions() {
        // Test 1: Unorm8 RGBA input -> automatic [0, 1] bounds -> sqrt(src.x) is domain-safe & in [0, 1]!
        let mut requires = Capabilities::default();
        requires.insert(Capability::FieldRead);
        requires.insert(Capability::FieldWrite);
        let unorm_schema =
            Schema::encoded(vec![Scalar::Float; 4], vec![Encoding::Unorm8; 4]).unwrap();
        let pbr_mod = validate(Module {
            manifest: Manifest {
                id: "pbr.gamma@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires,
                inputs: vec![Port {
                    name: "albedo".into(),
                    ty: PortType {
                        element: Type::Vec4,
                        shape: Shape::Grid,
                        schema: unorm_schema,
                    },
                }],
                params: vec![],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Grid,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Vec4,
                        op: Op::Sample(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Extract(ValueId(0), 0),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Intrinsic(Intrinsic::Sqrt, vec![ValueId(1)]),
                    },
                ],
                results: vec![ValueId(2)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();

        let pbr_cert = prove_module(
            &pbr_mod,
            &ProofAssumptions::default(),
            &["out >= 0.0".to_owned(), "out <= 1.0".to_owned()],
            SaturateLimits::default(),
        );
        assert!(pbr_cert.finite_output.is_proved(), "{pbr_cert:?}");
        assert!(pbr_cert.invariants[0].verdict.is_proved(), "{pbr_cert:?}");
        assert!(pbr_cert.invariants[1].verdict.is_proved(), "{pbr_cert:?}");

        // Test 2: Lorentzian `1.0 / (x * x + 1.0)` -> `x * x >= 0` via Interval::square!
        // Proves div-by-zero freedom, finiteness, and output in [0, 1] with ZERO assumptions!
        let mut req2 = Capabilities::default();
        req2.insert(Capability::FieldWrite);
        let lorentz = validate(Module {
            manifest: Manifest {
                id: "math.lorentz@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req2,
                inputs: vec![],
                params: vec![Param {
                    name: "x".into(),
                    ty: Type::Float,
                    default: Value::Float(0.0),
                }],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(1.0)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Add, ValueId(1), ValueId(2)),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Div, ValueId(2), ValueId(3)),
                    },
                ],
                results: vec![ValueId(4)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();

        let lcert = prove_module(
            &lorentz,
            &ProofAssumptions::default(),
            &["out >= 0.0".to_owned(), "out <= 1.0".to_owned()],
            SaturateLimits::default(),
        );
        assert!(lcert.no_div_zero.is_proved(), "{lcert:?}");
        assert!(lcert.finite_output.is_proved(), "{lcert:?}");
        assert!(lcert.invariants[0].verdict.is_proved(), "{lcert:?}");
        assert!(lcert.invariants[1].verdict.is_proved(), "{lcert:?}");
    }

    #[test]
    fn detects_unguarded_sqrt_and_proves_pythagorean_identity_invariant() {
        // Test A: unguarded `sqrt(x)` flags domain fault; `if x >= 0.0 { sqrt(x) } else { 0.0 }` proves finite!
        let mut req = Capabilities::default();
        req.insert(Capability::FieldWrite);
        let make_sqrt = |guarded: bool| -> Validated {
            let body = if guarded {
                vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Bool,
                        op: Op::Binary(BinaryOp::GreaterEqual, ValueId(0), ValueId(1)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::If {
                            condition: ValueId(2),
                            then: Block {
                                body: vec![Instruction {
                                    id: ValueId(4),
                                    ty: Type::Float,
                                    op: Op::Intrinsic(Intrinsic::Sqrt, vec![ValueId(0)]),
                                }],
                                result: ValueId(4),
                            },
                            otherwise: Block {
                                body: vec![Instruction {
                                    id: ValueId(5),
                                    ty: Type::Float,
                                    op: Op::Const(Value::Float(0.0)),
                                }],
                                result: ValueId(5),
                            },
                        },
                    },
                ]
            } else {
                vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Intrinsic(Intrinsic::Sqrt, vec![ValueId(0)]),
                    },
                ]
            };
            let res = if guarded { ValueId(3) } else { ValueId(1) };
            validate(Module {
                manifest: Manifest {
                    id: "math.sqrt_check@1".parse::<KernelId>().unwrap(),
                    mode: Mode::Map,
                    requires: req,
                    inputs: vec![],
                    params: vec![Param {
                        name: "x".into(),
                        ty: Type::Float,
                        default: Value::Float(1.0),
                    }],
                    outputs: vec![Port {
                        name: "out".into(),
                        ty: PortType {
                            element: Type::Float,
                            shape: Shape::Rows,
                            schema: Schema::new(vec![Scalar::Float]),
                        },
                    }],
                    memories: vec![],
                    budget: DEFAULT_BUDGET,
                },
                structs: vec![],
                functions: vec![],
                entry: Function {
                    name: "entry".into(),
                    args: vec![],
                    body,
                    results: vec![res],
                    bindings: vec![],
                },
                merge: None,
                init: None,
            })
            .unwrap()
        };

        let bad_cert = prove_module(
            &make_sqrt(false),
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        );
        assert!(
            !bad_cert.finite_output.is_proved(),
            "unguarded sqrt must not prove finite: {bad_cert:?}"
        );

        let good_cert = prove_module(
            &make_sqrt(true),
            &ProofAssumptions::default(),
            &["out >= 0.0".to_owned()],
            SaturateLimits::default(),
        );
        assert!(
            good_cert.finite_output.is_proved(),
            "guarded sqrt must prove finite: {good_cert:?}"
        );
        assert!(good_cert.invariants[0].verdict.is_proved(), "{good_cert:?}");

        // Test B: `sin(x)*sin(x) + cos(x)*cos(x)` proves `out == 1.0`, `out >= 1.0`, AND disproves `out > 1.0`!
        let trig = validate(Module {
            manifest: Manifest {
                id: "math.unit_circle@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "theta".into(),
                    ty: Type::Float,
                    default: Value::Float(0.0),
                }],
                outputs: vec![Port {
                    name: "r2".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Intrinsic(Intrinsic::Sin, vec![ValueId(0)]),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Intrinsic(Intrinsic::Cos, vec![ValueId(0)]),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Mul, ValueId(1), ValueId(1)),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Mul, ValueId(2), ValueId(2)),
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Add, ValueId(3), ValueId(4)),
                    },
                ],
                results: vec![ValueId(5)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();

        let tcert = prove_module(
            &trig,
            &ProofAssumptions::default(),
            &[
                "r2 == 1.0".to_owned(),
                "r2 >= 1.0".to_owned(),
                "r2 > 1.0".to_owned(),
            ],
            SaturateLimits::default(),
        );
        assert!(
            tcert.invariants[0].verdict.is_proved(),
            "r2 == 1.0: {tcert:?}"
        );
        assert!(
            tcert.invariants[1].verdict.is_proved(),
            "r2 >= 1.0: {tcert:?}"
        );
        assert!(
            tcert.invariants[2].verdict.is_disproved(),
            "r2 > 1.0 must be disproved: {tcert:?}"
        );
    }

    #[test]
    fn proves_domain_div_abs_guard_int_nonzero_until_loop_and_math_bounds() {
        let mut req = Capabilities::default();
        req.insert(Capability::FieldWrite);

        // 1. `(coord() + 0.5) / domain()` on a Grid kernel proves div-zero free & finite.
        let uv_mod = validate(Module {
            manifest: Manifest {
                id: "gfx.uv@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![],
                outputs: vec![Port {
                    name: "uv".into(),
                    ty: PortType {
                        element: Type::Vec2,
                        shape: Shape::Grid,
                        schema: Schema::new(vec![Scalar::Float, Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Vec2,
                        op: Op::Coord,
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.5)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Vec2,
                        op: Op::Binary(BinaryOp::Add, ValueId(0), ValueId(1)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Vec2,
                        op: Op::Domain,
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Vec2,
                        op: Op::Binary(BinaryOp::Div, ValueId(2), ValueId(3)),
                    },
                ],
                results: vec![ValueId(4)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let uv_cert = prove_module(
            &uv_mod,
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        );
        assert!(uv_cert.no_div_zero.is_proved(), "{uv_cert:?}");
        assert!(uv_cert.finite_output.is_proved(), "{uv_cert:?}");

        // 2. `let safe = if abs(d) > 0.001 { d } else { 0.001 }; 1.0 / safe`
        //    proves div-zero free, finite, and bounded within [-1000, 1000].
        let abs_guard = validate(Module {
            manifest: Manifest {
                id: "math.safe_rcp@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "d".into(),
                    ty: Type::Float,
                    default: Value::Float(1.0),
                }],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Intrinsic(Intrinsic::Abs, vec![ValueId(0)]),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.001)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Bool,
                        op: Op::Binary(BinaryOp::Greater, ValueId(1), ValueId(2)),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Float,
                        op: Op::If {
                            condition: ValueId(3),
                            then: Block {
                                body: vec![],
                                result: ValueId(0),
                            },
                            otherwise: Block {
                                body: vec![],
                                result: ValueId(2),
                            },
                        },
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(1.0)),
                    },
                    Instruction {
                        id: ValueId(6),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Div, ValueId(5), ValueId(4)),
                    },
                ],
                results: vec![ValueId(6)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let abs_cert = prove_module(
            &abs_guard,
            &ProofAssumptions::default(),
            &["out >= -1001.0".to_owned(), "out <= 1001.0".to_owned()],
            SaturateLimits::default(),
        );
        assert!(abs_cert.no_div_zero.is_proved(), "{abs_cert:?}");
        assert!(abs_cert.finite_output.is_proved(), "{abs_cert:?}");
        assert!(abs_cert.invariants[0].verdict.is_proved(), "{abs_cert:?}");
        assert!(abs_cert.invariants[1].verdict.is_proved(), "{abs_cert:?}");

        // 3. Integer `if n != 0 { 100 / n } else { 0 }` proves div-zero free & finite;
        //    float `if x != 0.0 { 1.0 / x } else { 0.0 }` proves div-zero free without
        //    falsely claiming finite bounds for arbitrarily tiny denominators.
        let int_nz = validate(Module {
            manifest: Manifest {
                id: "math.int_nz@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "n".into(),
                    ty: Type::Int,
                    default: Value::Int(1),
                }],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Int,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Int]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Int,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Bool,
                        op: Op::Binary(BinaryOp::NotEqual, ValueId(0), ValueId(1)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(100)),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Int,
                        op: Op::If {
                            condition: ValueId(2),
                            then: Block {
                                body: vec![Instruction {
                                    id: ValueId(5),
                                    ty: Type::Int,
                                    op: Op::Binary(BinaryOp::Div, ValueId(3), ValueId(0)),
                                }],
                                result: ValueId(5),
                            },
                            otherwise: Block {
                                body: vec![],
                                result: ValueId(1),
                            },
                        },
                    },
                ],
                results: vec![ValueId(4)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let int_cert = prove_module(
            &int_nz,
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        );
        assert!(int_cert.no_div_zero.is_proved(), "{int_cert:?}");
        assert!(int_cert.finite_output.is_proved(), "{int_cert:?}");

        let float_nz = validate(Module {
            manifest: Manifest {
                id: "math.float_nz@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "x".into(),
                    ty: Type::Float,
                    default: Value::Float(1.0),
                }],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Bool,
                        op: Op::Binary(BinaryOp::NotEqual, ValueId(0), ValueId(1)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(1.0)),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Float,
                        op: Op::If {
                            condition: ValueId(2),
                            then: Block {
                                body: vec![Instruction {
                                    id: ValueId(5),
                                    ty: Type::Float,
                                    op: Op::Binary(BinaryOp::Div, ValueId(3), ValueId(0)),
                                }],
                                result: ValueId(5),
                            },
                            otherwise: Block {
                                body: vec![],
                                result: ValueId(1),
                            },
                        },
                    },
                ],
                results: vec![ValueId(4)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let float_cert = prove_module(
            &float_nz,
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        );
        assert!(float_cert.no_div_zero.is_proved(), "{float_cert:?}");
        assert!(
            !float_cert.finite_output.is_proved(),
            "x != 0.0 alone may still overflow 1/x: {float_cert:?}"
        );

        // 4. Bounded `until` loop (FXAA edge-walk pattern):
        //    `loop 8 with m = vec2(0.0, 0.0) until m.y > 0.5 { vec2(m.x + 1.0, p) }`
        //    Iteration 0 always runs (`0.0 > 0.5` is false), so `m.x in [1, 8]` and `1 / m.x` is proved!
        let walk_mod = validate(Module {
            manifest: Manifest {
                id: "gfx.edge_walk@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "stop".into(),
                    ty: Type::Float,
                    default: Value::Float(0.0),
                }],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Vec2,
                        op: Op::Const(Value::Vec2([0.0, 0.0])),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.5)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(1.0)),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Vec2,
                        op: Op::Loop {
                            count: 8,
                            bound: None,
                            init: ValueId(1),
                            until: Some(Block {
                                body: vec![
                                    Instruction {
                                        id: ValueId(5),
                                        ty: Type::Vec2,
                                        op: Op::Carried,
                                    },
                                    Instruction {
                                        id: ValueId(6),
                                        ty: Type::Float,
                                        op: Op::Extract(ValueId(5), 1),
                                    },
                                    Instruction {
                                        id: ValueId(7),
                                        ty: Type::Bool,
                                        op: Op::Binary(BinaryOp::Greater, ValueId(6), ValueId(2)),
                                    },
                                ],
                                result: ValueId(7),
                            }),
                            body: Block {
                                body: vec![
                                    Instruction {
                                        id: ValueId(8),
                                        ty: Type::Vec2,
                                        op: Op::Carried,
                                    },
                                    Instruction {
                                        id: ValueId(9),
                                        ty: Type::Float,
                                        op: Op::Extract(ValueId(8), 0),
                                    },
                                    Instruction {
                                        id: ValueId(10),
                                        ty: Type::Float,
                                        op: Op::Binary(BinaryOp::Add, ValueId(9), ValueId(3)),
                                    },
                                    Instruction {
                                        id: ValueId(11),
                                        ty: Type::Vec2,
                                        op: Op::Construct(vec![ValueId(10), ValueId(0)]),
                                    },
                                ],
                                result: ValueId(11),
                            },
                        },
                    },
                    Instruction {
                        id: ValueId(12),
                        ty: Type::Float,
                        op: Op::Extract(ValueId(4), 0),
                    },
                    Instruction {
                        id: ValueId(13),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Div, ValueId(3), ValueId(12)),
                    },
                ],
                results: vec![ValueId(13)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let walk_cert = prove_module(
            &walk_mod,
            &ProofAssumptions::default(),
            &["out >= 0.125".to_owned(), "out <= 1.0".to_owned()],
            SaturateLimits::default(),
        );
        assert!(walk_cert.no_div_zero.is_proved(), "{walk_cert:?}");
        assert!(walk_cert.finite_output.is_proved(), "{walk_cert:?}");
        assert!(walk_cert.invariants[0].verdict.is_proved(), "{walk_cert:?}");
        assert!(walk_cert.invariants[1].verdict.is_proved(), "{walk_cert:?}");

        // 5. `exp(-k * k)` and `pow(clamp(x, 0.0, 1.0), 0.8)` both stay tightly inside `[0, 1]`,
        //    and `BitAnd(i, 255)` + `1 << clamp(bits, 0, 8)` prove tight non-zero bounds.
        let gauss_mod = validate(Module {
            manifest: Manifest {
                id: "math.gauss_pow@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![
                    Param {
                        name: "k".into(),
                        ty: Type::Float,
                        default: Value::Float(0.0),
                    },
                    Param {
                        name: "bits".into(),
                        ty: Type::Int,
                        default: Value::Int(4),
                    },
                ],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Unary(UnaryOp::Neg, ValueId(0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Mul, ValueId(1), ValueId(0)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Intrinsic(Intrinsic::Exp, vec![ValueId(2)]),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.8)),
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: Type::Float,
                        op: Op::Intrinsic(Intrinsic::Pow, vec![ValueId(3), ValueId(4)]),
                    },
                    Instruction {
                        id: ValueId(6),
                        ty: Type::Int,
                        op: Op::Param(1),
                    },
                    Instruction {
                        id: ValueId(7),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(7)),
                    },
                    Instruction {
                        id: ValueId(8),
                        ty: Type::Int,
                        op: Op::Binary(BinaryOp::BitAnd, ValueId(6), ValueId(7)),
                    },
                    Instruction {
                        id: ValueId(9),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(1)),
                    },
                    Instruction {
                        id: ValueId(10),
                        ty: Type::Int,
                        op: Op::Binary(BinaryOp::Shl, ValueId(9), ValueId(8)),
                    },
                    Instruction {
                        id: ValueId(11),
                        ty: Type::Float,
                        op: Op::Intrinsic(Intrinsic::ToFloat, vec![ValueId(10)]),
                    },
                    Instruction {
                        id: ValueId(12),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Div, ValueId(5), ValueId(11)),
                    },
                ],
                results: vec![ValueId(12)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let gauss_cert = prove_module(
            &gauss_mod,
            &ProofAssumptions::default(),
            &["out >= 0.0".to_owned(), "out <= 1.0".to_owned()],
            SaturateLimits::default(),
        );
        assert!(gauss_cert.no_div_zero.is_proved(), "{gauss_cert:?}");
        assert!(gauss_cert.finite_output.is_proved(), "{gauss_cert:?}");
        assert!(
            gauss_cert.invariants[0].verdict.is_proved(),
            "{gauss_cert:?}"
        );
        assert!(
            gauss_cert.invariants[1].verdict.is_proved(),
            "{gauss_cert:?}"
        );

        // 6. `clamp(log(max(x * x * 1e10, 0.0002)), 0.0, 1.0)`: even when the
        //    upper bound overflows `f32::MAX` (`may_be_inf = true`), `lo >= 0.0002 > 0`
        //    is strictly positive so `log` has no domain fault and `clamp` recovers `[0, 1]`.
        let log_clamp = validate(Module {
            manifest: Manifest {
                id: "math.log_clamp@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "x".into(),
                    ty: Type::Float,
                    default: Value::Float(1.0),
                }],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(1.0e10)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Mul, ValueId(1), ValueId(2)),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.0002)),
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: Type::Float,
                        op: Op::Intrinsic(Intrinsic::Max, vec![ValueId(3), ValueId(4)]),
                    },
                    Instruction {
                        id: ValueId(6),
                        ty: Type::Float,
                        op: Op::Intrinsic(Intrinsic::Log, vec![ValueId(5)]),
                    },
                    Instruction {
                        id: ValueId(7),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(std::f32::consts::LN_10)),
                    },
                    Instruction {
                        id: ValueId(8),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Div, ValueId(6), ValueId(7)),
                    },
                    Instruction {
                        id: ValueId(9),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.0)),
                    },
                    Instruction {
                        id: ValueId(10),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(1.0)),
                    },
                    Instruction {
                        id: ValueId(11),
                        ty: Type::Float,
                        op: Op::Intrinsic(
                            Intrinsic::Clamp,
                            vec![ValueId(8), ValueId(9), ValueId(10)],
                        ),
                    },
                ],
                results: vec![ValueId(11)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let lc_cert = prove_module(
            &log_clamp,
            &ProofAssumptions::default(),
            &["out >= 0.0".to_owned(), "out <= 1.0".to_owned()],
            SaturateLimits::default(),
        );
        assert!(lc_cert.finite_output.is_proved(), "{lc_cert:?}");
        assert!(lc_cert.invariants[0].verdict.is_proved(), "{lc_cert:?}");
        assert!(lc_cert.invariants[1].verdict.is_proved(), "{lc_cert:?}");
    }

    #[test]
    fn loop_widening_catches_delayed_div_zero_exponential_overflow_and_inf_through_abs_min_max() {
        let mut req = Capabilities::default();
        req.insert(Capability::FieldWrite);

        // 1. Delayed division-by-zero in both unrolled (`loop 100`) and widened (`loop 500`) loops:
        //    `loop N with s = vec2(0.0, 0.0) { vec2(s.x + 1000.0, s.y + k / (s.x - 5000.0)) }`
        //    Iteration 5 hits `s.x == 5000.0`, so `no_div_zero` MUST NOT be proved.
        for count in [100u32, 500u32] {
            let delayed_div = validate(Module {
                manifest: Manifest {
                    id: "sound.delayed_div@1".parse::<KernelId>().unwrap(),
                    mode: Mode::Map,
                    requires: req,
                    inputs: vec![],
                    params: vec![Param {
                        name: "k".into(),
                        ty: Type::Float,
                        default: Value::Float(1.0),
                    }],
                    outputs: vec![Port {
                        name: "out".into(),
                        ty: PortType {
                            element: Type::Float,
                            shape: Shape::Rows,
                            schema: Schema::new(vec![Scalar::Float]),
                        },
                    }],
                    memories: vec![],
                    budget: DEFAULT_BUDGET,
                },
                structs: vec![],
                functions: vec![],
                entry: Function {
                    name: "entry".into(),
                    args: vec![],
                    body: vec![
                        Instruction {
                            id: ValueId(0),
                            ty: Type::Vec2,
                            op: Op::Const(Value::Vec2([0.0, 0.0])),
                        },
                        Instruction {
                            id: ValueId(1),
                            ty: Type::Float,
                            op: Op::Param(0),
                        },
                        Instruction {
                            id: ValueId(2),
                            ty: Type::Float,
                            op: Op::Const(Value::Float(5000.0)),
                        },
                        Instruction {
                            id: ValueId(3),
                            ty: Type::Float,
                            op: Op::Const(Value::Float(1000.0)),
                        },
                        Instruction {
                            id: ValueId(4),
                            ty: Type::Vec2,
                            op: Op::Loop {
                                count,
                                bound: None,
                                init: ValueId(0),
                                until: None,
                                body: Block {
                                    body: vec![
                                        Instruction {
                                            id: ValueId(5),
                                            ty: Type::Vec2,
                                            op: Op::Carried,
                                        },
                                        Instruction {
                                            id: ValueId(6),
                                            ty: Type::Float,
                                            op: Op::Extract(ValueId(5), 0),
                                        },
                                        Instruction {
                                            id: ValueId(7),
                                            ty: Type::Float,
                                            op: Op::Extract(ValueId(5), 1),
                                        },
                                        Instruction {
                                            id: ValueId(8),
                                            ty: Type::Float,
                                            op: Op::Binary(BinaryOp::Sub, ValueId(6), ValueId(2)),
                                        },
                                        Instruction {
                                            id: ValueId(9),
                                            ty: Type::Float,
                                            op: Op::Binary(BinaryOp::Div, ValueId(1), ValueId(8)),
                                        },
                                        Instruction {
                                            id: ValueId(10),
                                            ty: Type::Float,
                                            op: Op::Binary(BinaryOp::Add, ValueId(6), ValueId(3)),
                                        },
                                        Instruction {
                                            id: ValueId(11),
                                            ty: Type::Float,
                                            op: Op::Binary(BinaryOp::Add, ValueId(7), ValueId(9)),
                                        },
                                        Instruction {
                                            id: ValueId(12),
                                            ty: Type::Vec2,
                                            op: Op::Construct(vec![ValueId(10), ValueId(11)]),
                                        },
                                    ],
                                    result: ValueId(12),
                                },
                            },
                        },
                        Instruction {
                            id: ValueId(13),
                            ty: Type::Float,
                            op: Op::Extract(ValueId(4), 1),
                        },
                    ],
                    results: vec![ValueId(13)],
                    bindings: vec![],
                },
                merge: None,
                init: None,
            })
            .unwrap();
            let cert = prove_module(
                &delayed_div,
                &ProofAssumptions::default(),
                &[],
                SaturateLimits::default(),
            );
            assert!(
                !cert.no_div_zero.is_proved(),
                "count={count} must catch delayed div-by-zero: {cert:?}"
            );
            assert!(
                !cert.finite_output.is_proved(),
                "count={count} must not prove finite: {cert:?}"
            );
        }

        // 2. Exponential growth (`x = x * 2.0` for 200 and 500 iterations starting from
        //    `max(init_x, 1.0)`) overflows `f32::MAX` and MUST NOT prove `finite_output`.
        for count in [200u32, 500u32] {
            let exp_loop = validate(Module {
                manifest: Manifest {
                    id: "sound.exp_overflow@1".parse::<KernelId>().unwrap(),
                    mode: Mode::Map,
                    requires: req,
                    inputs: vec![],
                    params: vec![Param {
                        name: "start".into(),
                        ty: Type::Float,
                        default: Value::Float(1.0),
                    }],
                    outputs: vec![Port {
                        name: "out".into(),
                        ty: PortType {
                            element: Type::Float,
                            shape: Shape::Rows,
                            schema: Schema::new(vec![Scalar::Float]),
                        },
                    }],
                    memories: vec![],
                    budget: DEFAULT_BUDGET,
                },
                structs: vec![],
                functions: vec![],
                entry: Function {
                    name: "entry".into(),
                    args: vec![],
                    body: vec![
                        Instruction {
                            id: ValueId(0),
                            ty: Type::Float,
                            op: Op::Param(0),
                        },
                        Instruction {
                            id: ValueId(1),
                            ty: Type::Float,
                            op: Op::Const(Value::Float(1.0)),
                        },
                        Instruction {
                            id: ValueId(2),
                            ty: Type::Float,
                            op: Op::Const(Value::Float(2.0)),
                        },
                        Instruction {
                            id: ValueId(3),
                            ty: Type::Float,
                            op: Op::Intrinsic(
                                Intrinsic::Clamp,
                                vec![ValueId(0), ValueId(1), ValueId(2)],
                            ),
                        },
                        Instruction {
                            id: ValueId(4),
                            ty: Type::Float,
                            op: Op::Loop {
                                count,
                                bound: None,
                                init: ValueId(3),
                                until: None,
                                body: Block {
                                    body: vec![
                                        Instruction {
                                            id: ValueId(5),
                                            ty: Type::Float,
                                            op: Op::Carried,
                                        },
                                        Instruction {
                                            id: ValueId(6),
                                            ty: Type::Float,
                                            op: Op::Binary(BinaryOp::Mul, ValueId(5), ValueId(2)),
                                        },
                                    ],
                                    result: ValueId(6),
                                },
                            },
                        },
                    ],
                    results: vec![ValueId(4)],
                    bindings: vec![],
                },
                merge: None,
                init: None,
            })
            .unwrap();
            let cert = prove_module(
                &exp_loop,
                &ProofAssumptions::default(),
                &[],
                SaturateLimits::default(),
            );
            assert!(
                !cert.finite_output.is_proved(),
                "count={count} exponential overflow must not prove finite: {cert:?}"
            );
        }

        // 3. `abs`/`min`/`max` must preserve `may_be_inf` when an operand exceeds `f32::MAX`.
        let inf_abs = validate(Module {
            manifest: Manifest {
                id: "sound.inf_abs@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "x".into(),
                    ty: Type::Float,
                    default: Value::Float(1.0),
                }],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(1.0e10)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Mul, ValueId(1), ValueId(2)),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Float,
                        op: Op::Intrinsic(Intrinsic::Abs, vec![ValueId(3)]),
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.0)),
                    },
                    Instruction {
                        id: ValueId(6),
                        ty: Type::Float,
                        op: Op::Intrinsic(Intrinsic::Max, vec![ValueId(4), ValueId(5)]),
                    },
                ],
                results: vec![ValueId(6)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let inf_cert = prove_module(
            &inf_abs,
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        );
        assert!(
            !inf_cert.finite_output.is_proved(),
            "abs/max must not erase f32::MAX overflow: {inf_cert:?}"
        );
    }

    #[test]
    fn additive_and_int_loops_preserve_soundness_and_tight_bounds() {
        let mut req = Capabilities::default();
        req.insert(Capability::FieldWrite);

        // 1. Carried-independent additive vector loop proves exact tight bounds (`<= 1152`).
        let add_ok = validate(Module {
            manifest: Manifest {
                id: "sound.add_vec@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "w".into(),
                    ty: Type::Float,
                    default: Value::Float(1.0),
                }],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(2.0)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Intrinsic(
                            Intrinsic::Clamp,
                            vec![ValueId(0), ValueId(1), ValueId(2)],
                        ),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Vector(Scalar::Float, 2),
                        op: Op::Construct(vec![ValueId(1), ValueId(1)]),
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: Type::Vector(Scalar::Float, 2),
                        op: Op::Loop {
                            count: 576,
                            bound: None,
                            init: ValueId(4),
                            until: None,
                            body: Block {
                                body: vec![
                                    Instruction {
                                        id: ValueId(6),
                                        ty: Type::Vector(Scalar::Float, 2),
                                        op: Op::Carried,
                                    },
                                    Instruction {
                                        id: ValueId(7),
                                        ty: Type::Float,
                                        op: Op::Extract(ValueId(6), 0),
                                    },
                                    Instruction {
                                        id: ValueId(8),
                                        ty: Type::Float,
                                        op: Op::Extract(ValueId(6), 1),
                                    },
                                    Instruction {
                                        id: ValueId(9),
                                        ty: Type::Float,
                                        op: Op::Binary(BinaryOp::Add, ValueId(7), ValueId(3)),
                                    },
                                    Instruction {
                                        id: ValueId(10),
                                        ty: Type::Float,
                                        op: Op::Binary(BinaryOp::Add, ValueId(8), ValueId(3)),
                                    },
                                    Instruction {
                                        id: ValueId(11),
                                        ty: Type::Vector(Scalar::Float, 2),
                                        op: Op::Construct(vec![ValueId(9), ValueId(10)]),
                                    },
                                ],
                                result: ValueId(11),
                            },
                        },
                    },
                    Instruction {
                        id: ValueId(12),
                        ty: Type::Float,
                        op: Op::Extract(ValueId(5), 1),
                    },
                ],
                results: vec![ValueId(12)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let add_ok_cert = prove_module(
            &add_ok,
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        );
        assert!(add_ok_cert.finite_output.is_proved(), "{add_ok_cert:?}");
        let iv = add_ok_cert.output_bounds[0].scalars[0].interval;
        assert!(
            iv.lo >= 0.0 && iv.hi <= 1152.001,
            "expected [0, 1152], got {:?}",
            iv
        );

        // 2. Carried-independent additive loop that overflows f32::MAX must NOT prove finite.
        let add_ovf = validate(Module {
            manifest: Manifest {
                id: "sound.add_ovf@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "s".into(),
                    ty: Type::Float,
                    default: Value::Float(1.0e36),
                }],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Float,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(0.0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(1.0)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Float,
                        op: Op::Intrinsic(
                            Intrinsic::Clamp,
                            vec![ValueId(0), ValueId(1), ValueId(2)],
                        ),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Float,
                        op: Op::Const(Value::Float(1.0e36)),
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: Type::Float,
                        op: Op::Binary(BinaryOp::Mul, ValueId(3), ValueId(4)),
                    },
                    Instruction {
                        id: ValueId(6),
                        ty: Type::Float,
                        op: Op::Loop {
                            count: 1024,
                            bound: None,
                            init: ValueId(1),
                            until: None,
                            body: Block {
                                body: vec![
                                    Instruction {
                                        id: ValueId(7),
                                        ty: Type::Float,
                                        op: Op::Carried,
                                    },
                                    Instruction {
                                        id: ValueId(8),
                                        ty: Type::Float,
                                        op: Op::Binary(BinaryOp::Add, ValueId(7), ValueId(5)),
                                    },
                                ],
                                result: ValueId(8),
                            },
                        },
                    },
                ],
                results: vec![ValueId(6)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let add_ovf_cert = prove_module(
            &add_ovf,
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        );
        assert!(
            !add_ovf_cert.finite_output.is_proved(),
            "1024 * 1e36 exceeds f32::MAX and must not prove finite: {add_ovf_cert:?}"
        );

        // 3. Int loop stays finite within i32 range, and delayed int div-zero is still caught.
        let int_div = validate(Module {
            manifest: Manifest {
                id: "sound.int_div@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "k".into(),
                    ty: Type::Int,
                    default: Value::Int(100),
                }],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Int,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Int]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Int,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(0)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(1000)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(5000)),
                    },
                    Instruction {
                        id: ValueId(4),
                        ty: Type::Vector(Scalar::Int, 2),
                        op: Op::Construct(vec![ValueId(1), ValueId(1)]),
                    },
                    Instruction {
                        id: ValueId(5),
                        ty: Type::Vector(Scalar::Int, 2),
                        op: Op::Loop {
                            count: 400,
                            bound: None,
                            init: ValueId(4),
                            until: None,
                            body: Block {
                                body: vec![
                                    Instruction {
                                        id: ValueId(6),
                                        ty: Type::Vector(Scalar::Int, 2),
                                        op: Op::Carried,
                                    },
                                    Instruction {
                                        id: ValueId(7),
                                        ty: Type::Int,
                                        op: Op::Extract(ValueId(6), 0),
                                    },
                                    Instruction {
                                        id: ValueId(8),
                                        ty: Type::Int,
                                        op: Op::Extract(ValueId(6), 1),
                                    },
                                    Instruction {
                                        id: ValueId(9),
                                        ty: Type::Int,
                                        op: Op::Binary(BinaryOp::Add, ValueId(7), ValueId(2)),
                                    },
                                    Instruction {
                                        id: ValueId(10),
                                        ty: Type::Int,
                                        op: Op::Binary(BinaryOp::Sub, ValueId(9), ValueId(3)),
                                    },
                                    Instruction {
                                        id: ValueId(11),
                                        ty: Type::Int,
                                        op: Op::Binary(BinaryOp::Div, ValueId(0), ValueId(10)),
                                    },
                                    Instruction {
                                        id: ValueId(12),
                                        ty: Type::Int,
                                        op: Op::Binary(BinaryOp::Add, ValueId(8), ValueId(11)),
                                    },
                                    Instruction {
                                        id: ValueId(13),
                                        ty: Type::Vector(Scalar::Int, 2),
                                        op: Op::Construct(vec![ValueId(9), ValueId(12)]),
                                    },
                                ],
                                result: ValueId(13),
                            },
                        },
                    },
                    Instruction {
                        id: ValueId(14),
                        ty: Type::Int,
                        op: Op::Extract(ValueId(5), 0),
                    },
                ],
                results: vec![ValueId(14)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let int_cert = prove_module(
            &int_div,
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        );
        assert!(
            int_cert.output_bounds[0].finite,
            "int output bound must stay finite: {int_cert:?}"
        );
        assert!(
            !int_cert.no_div_zero.is_proved(),
            "delayed int div-zero at iter 5 must be detected: {int_cert:?}"
        );

        // 4. Clean Int loop (`loop 1000` with nonlinear `b = b * 2 + 1`) widens to finite i32 range.
        let int_clean = validate(Module {
            manifest: Manifest {
                id: "sound.int_clean@1".parse::<KernelId>().unwrap(),
                mode: Mode::Map,
                requires: req,
                inputs: vec![],
                params: vec![Param {
                    name: "seed".into(),
                    ty: Type::Int,
                    default: Value::Int(1),
                }],
                outputs: vec![Port {
                    name: "out".into(),
                    ty: PortType {
                        element: Type::Int,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Int]),
                    },
                }],
                memories: vec![],
                budget: DEFAULT_BUDGET,
            },
            structs: vec![],
            functions: vec![],
            entry: Function {
                name: "entry".into(),
                args: vec![],
                body: vec![
                    Instruction {
                        id: ValueId(0),
                        ty: Type::Int,
                        op: Op::Param(0),
                    },
                    Instruction {
                        id: ValueId(1),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(2)),
                    },
                    Instruction {
                        id: ValueId(2),
                        ty: Type::Int,
                        op: Op::Const(Value::Int(1)),
                    },
                    Instruction {
                        id: ValueId(3),
                        ty: Type::Int,
                        op: Op::Loop {
                            count: 1000,
                            bound: None,
                            init: ValueId(0),
                            until: None,
                            body: Block {
                                body: vec![
                                    Instruction {
                                        id: ValueId(4),
                                        ty: Type::Int,
                                        op: Op::Carried,
                                    },
                                    Instruction {
                                        id: ValueId(5),
                                        ty: Type::Int,
                                        op: Op::Binary(BinaryOp::Mul, ValueId(4), ValueId(1)),
                                    },
                                    Instruction {
                                        id: ValueId(6),
                                        ty: Type::Int,
                                        op: Op::Binary(BinaryOp::Add, ValueId(5), ValueId(2)),
                                    },
                                ],
                                result: ValueId(6),
                            },
                        },
                    },
                ],
                results: vec![ValueId(3)],
                bindings: vec![],
            },
            merge: None,
            init: None,
        })
        .unwrap();
        let int_clean_cert = prove_module(
            &int_clean,
            &ProofAssumptions::default(),
            &[],
            SaturateLimits::default(),
        );
        assert!(
            int_clean_cert.finite_output.is_proved() && int_clean_cert.no_div_zero.is_proved(),
            "nonlinear wrapping Int loop must stay finite within i32 range: {int_clean_cert:?}"
        );
    }
}
