//! Canonical Field element indexing and single-pass summary statistics.
//!
//! Shared by session observations, the creation protocol (`read` / `trial`),
//! and the `entelechy inspect` command so coordinate mapping and per-scalar
//! statistics have one owner.

use std::collections::BTreeMap;
use std::fmt;

use entelechy_kernel::{Domain, FieldData, Number, Scalar};

/// Maximum distinct integer/boolean values tracked per scalar column for
/// discrete histograms.
pub const MAX_HISTOGRAM_BUCKETS: usize = 64;

/// Element coordinate inside a Field: flat index `[i]`, 2D Grid `[x, y]`, or
/// 3D Volume `[x, y, z]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementIndex {
    /// Linear index along the Field (`x` fastest, then `y`, then `z`).
    Flat(u32),
    /// 2D column and row on a `Grid`.
    Grid(u32, u32),
    /// 3D column, row, and depth slice on a `Volume`.
    Volume(u32, u32, u32),
}

impl ElementIndex {
    /// Parses `i`, `x, y`, or `x, y, z` into an [`ElementIndex`].
    pub fn parse(text: &str) -> Result<Self, String> {
        let parts: Vec<&str> = text.split(',').map(str::trim).collect();
        let coord = |part: &str| {
            part.parse::<u32>()
                .map_err(|_| format!("element index `{part}` is not a whole number"))
        };
        match parts.as_slice() {
            [i] => Ok(Self::Flat(coord(i)?)),
            [x, y] => Ok(Self::Grid(coord(x)?, coord(y)?)),
            [x, y, z] => Ok(Self::Volume(coord(x)?, coord(y)?, coord(z)?)),
            _ => Err(
                "element index takes 1, 2, or 3 whole numbers: `[i]`, `[x, y]`, or `[x, y, z]`"
                    .to_owned(),
            ),
        }
    }

    /// Maps a flat linear element offset into the natural coordinate of `domain`.
    pub fn of_flat(domain: Domain, index: usize) -> Self {
        match domain {
            Domain::Rows(_) => Self::Flat(index as u32),
            Domain::Grid(w, _) => {
                let w = (w as usize).max(1);
                Self::Grid((index % w) as u32, (index / w) as u32)
            }
            Domain::Volume(w, h, _) => {
                let w = (w as usize).max(1);
                let h = (h as usize).max(1);
                let plane = w * h;
                Self::Volume(
                    (index % w) as u32,
                    ((index / w) % h) as u32,
                    (index / plane) as u32,
                )
            }
        }
    }

    /// Resolves this coordinate against `domain` into a flat element offset.
    ///
    /// Checks 2D/3D shape and bounds; linear `Flat(i)` returns `Ok(i)` so the
    /// Host or caller reports out-of-bounds consistently.
    pub fn to_flat(self, domain: Domain) -> Result<u32, String> {
        match self {
            Self::Flat(i) => Ok(i),
            Self::Grid(x, y) => match domain {
                Domain::Grid(w, h) => {
                    if x >= w || y >= h {
                        return Err(format!("coordinate ({x}, {y}) is outside {w}x{h} grid"));
                    }
                    Ok(y * w + x)
                }
                other => Err(format!(
                    "2D index `[{x}, {y}]` requires a Grid output, found {other}"
                )),
            },
            Self::Volume(x, y, z) => match domain {
                Domain::Volume(w, h, d) => {
                    if x >= w || y >= h || z >= d {
                        return Err(format!(
                            "coordinate ({x}, {y}, {z}) is outside {w}x{h}x{d} volume"
                        ));
                    }
                    Ok((z * h + y) * w + x)
                }
                other => Err(format!(
                    "3D index `[{x}, {y}, {z}]` requires a Volume output, found {other}"
                )),
            },
        }
    }

    /// Returns this coordinate as a `[x, y, z]` triple (matching `trace`).
    pub fn to_triple(self) -> [u32; 3] {
        match self {
            Self::Flat(i) => [i, 0, 0],
            Self::Grid(x, y) => [x, y, 0],
            Self::Volume(x, y, z) => [x, y, z],
        }
    }
}

impl fmt::Display for ElementIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Flat(i) => write!(f, "{i}"),
            Self::Grid(x, y) => write!(f, "{x}, {y}"),
            Self::Volume(x, y, z) => write!(f, "{x}, {y}, {z}"),
        }
    }
}

/// Summary statistics for one logical scalar column of a Field.
#[derive(Clone, Debug)]
pub struct ScalarSummary {
    /// Scalar type (`Float`, `Double`, `Int`, `Long`, `Bool`).
    pub scalar: Scalar,
    /// Number of finite elements observed.
    pub finite: u64,
    /// Minimum finite value and its element coordinate.
    pub min: Option<(f64, ElementIndex)>,
    /// Maximum finite value and its element coordinate.
    pub max: Option<(f64, ElementIndex)>,
    /// Sum of finite values.
    pub sum: f64,
    /// Arithmetic mean of finite values.
    pub mean: Option<f64>,
    /// Root mean square of finite values.
    pub rms: Option<f64>,
    /// Elements whose numeric value was not `0.0`.
    pub nonzero: u64,
    /// Count of `NaN` elements.
    pub nan: u64,
    /// Count of infinite elements.
    pub inf: u64,
    /// First non-finite element coordinate in this column, if any.
    pub first_nonfinite: Option<ElementIndex>,
    /// Exact value counts for discrete `Int`/`Long`/`Bool` columns with at
    /// most [`MAX_HISTOGRAM_BUCKETS`] distinct values; `None` for float
    /// columns or higher cardinality.
    pub histogram: Option<Vec<(i64, u64)>>,
}

/// Single-pass summary statistics across every element of a Field.
#[derive(Clone, Debug)]
pub struct FieldSummary {
    /// Field domain.
    pub domain: Domain,
    /// Per-scalar statistics in layout order (64-bit `Double`/`Long` counted
    /// once per scalar).
    pub scalars: Vec<ScalarSummary>,
    /// Total non-finite scalar values across all columns (`nan + inf`).
    pub nonfinite: u64,
    /// Total `NaN` scalar values across all columns.
    pub nan: u64,
    /// Total infinite scalar values across all columns.
    pub inf: u64,
    /// First element containing any non-finite value, if any.
    pub first_nonfinite: Option<ElementIndex>,
}

/// Computes per-scalar statistics and non-finite totals for `data` in a single
/// pass without widening narrow storage into a second full copy.
pub fn summarize(data: &FieldData) -> FieldSummary {
    struct Acc {
        scalar: Scalar,
        word_offset: usize,
        min: f64,
        min_at: Option<usize>,
        max: f64,
        max_at: Option<usize>,
        sum: f64,
        sum_sq: f64,
        finite: u64,
        nonzero: u64,
        nan: u64,
        inf: u64,
        first_nonfinite: Option<usize>,
        hist: Option<BTreeMap<i64, u64>>,
    }

    let domain = data.domain();
    let schema = data.schema();
    let count = domain.count();
    let per = schema.value_words().max(1);
    let storage = data.storage();
    let wide = schema.is_wide();

    let mut accs = Vec::new();
    let scalars = schema.scalars();
    let mut word = 0usize;
    while word < scalars.len() {
        let scalar = scalars[word];
        let discrete = matches!(scalar, Scalar::Int | Scalar::Long | Scalar::Bool);
        accs.push(Acc {
            scalar,
            word_offset: word,
            min: f64::INFINITY,
            min_at: None,
            max: f64::NEG_INFINITY,
            max_at: None,
            sum: 0.0,
            sum_sq: 0.0,
            finite: 0,
            nonzero: 0,
            nan: 0,
            inf: 0,
            first_nonfinite: None,
            hist: discrete.then(BTreeMap::new),
        });
        word += scalar.words();
    }

    let mut first_bad: Option<usize> = None;
    let mut scratch = vec![0u32; per];
    for elem in 0..count {
        let words: &[u32] = if wide {
            &storage[elem * per..(elem + 1) * per]
        } else {
            for (w, slot) in scratch.iter_mut().enumerate() {
                *slot = schema.load(storage, elem, w);
            }
            &scratch
        };
        for acc in &mut accs {
            let w0 = words.get(acc.word_offset).copied().unwrap_or(0);
            let number = match acc.scalar {
                Scalar::Float => Number::Float(f32::from_bits(w0)),
                Scalar::Int => Number::Int(w0 as i32),
                Scalar::Bool => Number::Bool(w0 != 0),
                Scalar::Double => {
                    let w1 = words.get(acc.word_offset + 1).copied().unwrap_or(0);
                    Number::Double(f64::from_bits(u64::from(w0) | (u64::from(w1) << 32)))
                }
                Scalar::Long => {
                    let w1 = words.get(acc.word_offset + 1).copied().unwrap_or(0);
                    Number::Long((u64::from(w0) | (u64::from(w1) << 32)) as i64)
                }
            };
            let (v, discrete_key) = match number {
                Number::Float(v) => (f64::from(v), None),
                Number::Double(v) => (v, None),
                Number::Int(v) => (f64::from(v), Some(i64::from(v))),
                Number::Long(v) => (v as f64, Some(v)),
                Number::Bool(v) => (f64::from(u8::from(v)), Some(i64::from(v))),
            };
            if v != 0.0 {
                acc.nonzero += 1;
            }
            if v.is_finite() {
                if v < acc.min || acc.min_at.is_none() {
                    acc.min = v;
                    acc.min_at = Some(elem);
                }
                if v > acc.max || acc.max_at.is_none() {
                    acc.max = v;
                    acc.max_at = Some(elem);
                }
                acc.sum += v;
                acc.sum_sq += v * v;
                acc.finite += 1;
                if let (Some(map), Some(key)) = (&mut acc.hist, discrete_key) {
                    if let Some(entry) = map.get_mut(&key) {
                        *entry += 1;
                    } else if map.len() < MAX_HISTOGRAM_BUCKETS {
                        map.insert(key, 1);
                    } else {
                        acc.hist = None;
                    }
                }
            } else {
                if v.is_nan() {
                    acc.nan += 1;
                } else {
                    acc.inf += 1;
                }
                if acc.first_nonfinite.is_none() {
                    acc.first_nonfinite = Some(elem);
                }
                if first_bad.is_none() {
                    first_bad = Some(elem);
                }
            }
        }
    }

    let total_nan: u64 = accs.iter().map(|s| s.nan).sum();
    let total_inf: u64 = accs.iter().map(|s| s.inf).sum();
    let scalars = accs
        .into_iter()
        .map(|acc| {
            let mean = (acc.finite > 0).then(|| acc.sum / acc.finite as f64);
            let rms = (acc.finite > 0).then(|| (acc.sum_sq / acc.finite as f64).sqrt());
            ScalarSummary {
                scalar: acc.scalar,
                finite: acc.finite,
                min: acc
                    .min_at
                    .map(|at| (acc.min, ElementIndex::of_flat(domain, at))),
                max: acc
                    .max_at
                    .map(|at| (acc.max, ElementIndex::of_flat(domain, at))),
                sum: acc.sum,
                mean,
                rms,
                nonzero: acc.nonzero,
                nan: acc.nan,
                inf: acc.inf,
                first_nonfinite: acc
                    .first_nonfinite
                    .map(|at| ElementIndex::of_flat(domain, at)),
                histogram: acc.hist.map(|map| map.into_iter().collect()),
            }
        })
        .collect();

    FieldSummary {
        domain,
        scalars,
        nonfinite: total_nan + total_inf,
        nan: total_nan,
        inf: total_inf,
        first_nonfinite: first_bad.map(|at| ElementIndex::of_flat(domain, at)),
    }
}
