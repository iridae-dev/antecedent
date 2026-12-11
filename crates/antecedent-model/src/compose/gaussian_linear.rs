//! Conditioning a continuous joint law on declared linear functionals.
//!
//! A functional is a row of declared `(coordinate, weight)` terms, so a sum, a mean or an
//! end-of-window value over a declared window is the same object here as in every other
//! consumer of [`AggregateOperator`]. Evidence on functionals reaches a law in three ways.
//!
//! * [`condition_gaussian_linear`]: exact conditioning of a Gaussian law on `y = A x + e`,
//!   `e ~ N(0, R)` with `R` diagonal and possibly zero. A redundant but consistent set of
//!   functionals is accepted through the range of `S = A Sigma A' + R`; an inconsistent set
//!   is a typed refusal naming the functionals that cannot be reproduced from the others.
//! * [`condition_draws_on_intervals`] and [`condition_draws_on_values`]: self-normalised
//!   importance weighting of jointly aligned draws, with the effective sample size and the
//!   Monte Carlo standard error of every requested summary.
//! * [`gaussian_linear_update`]: the linear update of the draws for exact value evidence,
//!   which has probability zero on a continuous law. It is returned only under the label
//!   [`UpdateLabel::GaussianLinearApproximation`]; the bias a non-Gaussian law adds to it is
//!   not estimated.
//!
//! # Tolerances
//!
//! * Rank of `S`: the pivoted Cholesky stops when the largest remaining diagonal is at most
//!   `k * eps * max_i scale_i`, where `k` is the number of functionals, `eps` the machine
//!   epsilon and `scale_i = sum_ab |a_ia| |Sigma_ab| |a_ib| + R_i` the size of the terms
//!   that formed `S_ii`. A diagonal below that is rounding of the sum, not variance.
//! * Consistency: a functional outside the pivoted set is reproducible when its residual
//!   outside the range is at most `sqrt(rank tolerance) + 16 k eps (|y_i| + sum |w| |mu|)`.
//!   The first term is the standard deviation of the directions the rank decision discarded;
//!   the second is the rounding of the residual itself.
//! * Evidence log density: with respect to the Hausdorff measure on the range of `S`, using
//!   the pseudo-determinant. It is the ordinary normal log density when `S` has full rank.
//!
//! Sizes are whatever the caller declares. Work is admitted against the context's
//! composition work limit and bytes against its memory pool before anything is allocated,
//! and cancellation is polled in every loop over draws and functionals.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_core::ExecutionContext;
use antecedent_core::execution::{AdmissionError, AdmissionLease};
use antecedent_core::identity::{CanonicalWriter, SemanticDigest};

use crate::aggregate::AggregateOperator;
use crate::error::ModelError;

const TAG_FUNCTIONALS: &str = "antecedent.model.compose.linear_functionals.v1";
const TAG_CONDITIONED: &str = "antecedent.model.compose.gaussian_linear_conditioned.v1";

fn ln_two_pi() -> f64 {
    (2.0 * std::f64::consts::PI).ln()
}

// ----------------------------------------------------------------- errors

/// Why a kernel was not admitted to run.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum AdmissionRefusal {
    /// The execution context was cancelled.
    #[error("the computation was cancelled")]
    Cancelled,
    /// The estimated work exceeds the context's composition work limit.
    #[error("the estimated work {required_work} exceeds the composition work limit {limit}")]
    WorkLimit {
        /// Estimated multiply-adds (saturating at `u64::MAX`).
        required_work: u64,
        /// The limit in force.
        limit: u64,
    },
    /// The planned allocation exceeds the context's memory pool.
    #[error("the computation needs {required_bytes} bytes, limit {limit_bytes}")]
    Memory {
        /// Bytes the plan needs (saturating at `u64::MAX`).
        required_bytes: u64,
        /// The limit in force.
        limit_bytes: u64,
    },
}

/// Admit `work` multiply-adds and `cells` `f64` cells against `ctx`. The returned lease holds
/// the bytes until it is dropped.
pub(crate) fn admit_kernel(
    ctx: &ExecutionContext,
    work: u128,
    cells: u128,
) -> Result<AdmissionLease, AdmissionRefusal> {
    poll(ctx)?;
    let limit = ctx.composition_work_limit();
    if work > u128::from(limit) {
        return Err(AdmissionRefusal::WorkLimit {
            required_work: u64::try_from(work).unwrap_or(u64::MAX),
            limit,
        });
    }
    let required_bytes = u64::try_from(cells.saturating_mul(8)).unwrap_or(u64::MAX);
    ctx.acquire_admission(0, required_bytes).map_err(|error| match error {
        AdmissionError::Cancelled => AdmissionRefusal::Cancelled,
        _ => AdmissionRefusal::Memory {
            required_bytes,
            limit_bytes: ctx
                .memory_limit_bytes()
                .unwrap_or_else(|| ctx.admission().available().bytes()),
        },
    })
}

/// Cooperative cancellation poll.
pub(crate) fn poll(ctx: &ExecutionContext) -> Result<(), AdmissionRefusal> {
    if ctx.cancellation.is_cancelled() { Err(AdmissionRefusal::Cancelled) } else { Ok(()) }
}

/// Why a draw set cannot be used as a joint law.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum DrawLawError {
    /// The draw buffer does not match the declared shape.
    #[error("draw set shape: {0}")]
    Shape(String),
    /// A draw holds a value that is not finite.
    #[error("draw {draw}, coordinate {coordinate} is not finite")]
    NotFinite {
        /// Row of the draw.
        draw: usize,
        /// Column of the coordinate.
        coordinate: usize,
    },
    /// The columns are independent marginals: a row is not one joint realization, so a
    /// functional of several coordinates has no value on it.
    #[error("the draws are independent marginals, not jointly aligned realizations")]
    IndependentMarginals,
}

/// Why conditioning on linear functionals was refused.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum LinearConditioningError {
    /// Not admitted: cancelled, over the work limit or over the memory pool.
    #[error(transparent)]
    Admission(#[from] AdmissionRefusal),
    /// The draws are not usable as a joint law.
    #[error(transparent)]
    Draws(#[from] DrawLawError),
    /// A model-layer error (an aggregate operator refusal).
    #[error(transparent)]
    Model(#[from] ModelError),
    /// An input has the wrong shape or an inconsistent declaration.
    #[error("linear functionals: {0}")]
    Shape(String),
    /// An input value is not finite.
    #[error("linear functionals: {0} is not finite")]
    NotFinite(String),
    /// A noise variance is negative or not finite.
    #[error(
        "functional `{functional}` has noise variance {variance}; it must be finite and non-negative"
    )]
    InvalidNoise {
        /// The functional.
        functional: String,
        /// The declared variance.
        variance: f64,
    },
    /// A likelihood weight needs a positive noise variance; exact value evidence on draws has
    /// probability zero.
    #[error(
        "functional `{functional}` has zero noise variance: exact value evidence on draws has \
         probability zero; use the labelled linear update"
    )]
    ZeroNoiseLikelihood {
        /// The functional.
        functional: String,
    },
    /// The covariance is not symmetric to rounding.
    #[error("the covariance is not symmetric: entries ({row}, {column}) differ by {difference}")]
    NotSymmetric {
        /// Row.
        row: usize,
        /// Column.
        column: usize,
        /// The absolute difference.
        difference: f64,
    },
    /// The evidence has probability zero under the law: the values are not reproducible from
    /// the functionals that determine the others.
    #[error(
        "the evidence has probability zero: functionals {functionals:?} are determined by \
         {dependent_on:?} and their values differ from that determination by {residual} \
         (tolerance {tolerance})"
    )]
    ImpossibleEvidence {
        /// The functionals whose value cannot be reproduced.
        functionals: Vec<String>,
        /// The functionals that determine them.
        dependent_on: Vec<String>,
        /// The largest residual outside the range.
        residual: f64,
        /// The tolerance it exceeded.
        tolerance: f64,
    },
    /// No draw satisfies the evidence.
    #[error(
        "no draw of {n_draws} satisfies the evidence; its probability is estimated to be below \
         {probability_bound}"
    )]
    NoAcceptedDraws {
        /// Draws examined.
        n_draws: usize,
        /// Upper bound on the evidence probability supported by the draws (`1 / n_draws`).
        probability_bound: f64,
    },
    /// An intermediate result cannot be represented.
    #[error("numerical failure: {0}")]
    Numerical(String),
}

// ------------------------------------------------------------ draw alignment

/// Whether row `i` of every column of a draw set is one joint realization.
///
/// Mirrors the alignment flag of a distribution artifact; this crate does not depend on the
/// artifact type, so the caller states it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DrawPairing {
    /// Each row is one joint realization across every coordinate.
    Joint,
    /// The columns are independently sampled marginals; row pairing is invalid.
    IndependentMarginals,
}

/// Jointly aligned draws: `n_draws` rows by `n_coords` columns, row-major, all finite.
#[derive(Clone, Copy, Debug)]
pub struct DrawLaw<'a> {
    data: &'a [f64],
    n_draws: usize,
    n_coords: usize,
}

impl<'a> DrawLaw<'a> {
    /// Wrap `data` as `n_draws` joint draws of `n_coords` coordinates.
    ///
    /// # Errors
    /// [`DrawLawError::IndependentMarginals`] when `pairing` is not joint;
    /// [`DrawLawError::Shape`] for no draws, no coordinates or a buffer of another length;
    /// [`DrawLawError::NotFinite`] naming the first non-finite cell.
    pub fn new(
        data: &'a [f64],
        n_draws: usize,
        n_coords: usize,
        pairing: DrawPairing,
    ) -> Result<Self, DrawLawError> {
        if pairing != DrawPairing::Joint {
            return Err(DrawLawError::IndependentMarginals);
        }
        if n_draws == 0 || n_coords == 0 {
            return Err(DrawLawError::Shape("a draw set needs a draw and a coordinate".into()));
        }
        if n_draws.checked_mul(n_coords) != Some(data.len()) {
            return Err(DrawLawError::Shape(format!(
                "{} values for {n_draws} draws of {n_coords} coordinates",
                data.len()
            )));
        }
        if let Some(position) = data.iter().position(|value| !value.is_finite()) {
            return Err(DrawLawError::NotFinite {
                draw: position / n_coords,
                coordinate: position % n_coords,
            });
        }
        Ok(Self { data, n_draws, n_coords })
    }

    /// Number of draws.
    #[must_use]
    pub const fn n_draws(&self) -> usize {
        self.n_draws
    }

    /// Number of coordinates.
    #[must_use]
    pub const fn n_coords(&self) -> usize {
        self.n_coords
    }

    /// Draw `i` across all coordinates.
    ///
    /// # Panics
    /// When `i >= n_draws()`.
    #[must_use]
    pub fn draw(&self, i: usize) -> &'a [f64] {
        &self.data[i * self.n_coords..(i + 1) * self.n_coords]
    }
}

// -------------------------------------------------------------- functionals

/// Declared linear functionals `A x`: named rows of `(coordinate, weight)` terms.
///
/// Rows keep declaration order, because evidence values are given in that order.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearFunctionals {
    n_inputs: usize,
    names: Vec<String>,
    rows: Vec<Vec<(usize, f64)>>,
}

impl LinearFunctionals {
    /// Functionals from plain named rows; terms may be in any order.
    ///
    /// # Errors
    /// [`LinearConditioningError::Shape`] for no rows, an empty or repeated name, a row with
    /// no terms, a coordinate out of range, a coordinate repeated in a row or a zero weight;
    /// [`LinearConditioningError::NotFinite`] for a non-finite weight.
    pub fn from_rows(
        n_inputs: usize,
        rows: Vec<(String, Vec<(usize, f64)>)>,
    ) -> Result<Self, LinearConditioningError> {
        if rows.is_empty() {
            return Err(LinearConditioningError::Shape("no functionals declared".into()));
        }
        let mut seen = BTreeSet::new();
        let mut names = Vec::with_capacity(rows.len());
        let mut terms = Vec::with_capacity(rows.len());
        for (name, mut row) in rows {
            if name.is_empty() {
                return Err(LinearConditioningError::Shape("a functional has no name".into()));
            }
            if !seen.insert(name.clone()) {
                return Err(LinearConditioningError::Shape(format!(
                    "functional `{name}` is declared twice"
                )));
            }
            if row.is_empty() {
                return Err(LinearConditioningError::Shape(format!(
                    "functional `{name}` has no terms"
                )));
            }
            row.sort_by_key(|term| term.0);
            for &(coordinate, weight) in &row {
                if coordinate >= n_inputs {
                    return Err(LinearConditioningError::Shape(format!(
                        "functional `{name}`: coordinate {coordinate} is out of range for \
                         {n_inputs} coordinates"
                    )));
                }
                if !weight.is_finite() {
                    return Err(LinearConditioningError::NotFinite(format!(
                        "the weight of functional `{name}` at coordinate {coordinate}"
                    )));
                }
                if weight.abs() <= 0.0 {
                    return Err(LinearConditioningError::Shape(format!(
                        "functional `{name}`: weight at coordinate {coordinate} is zero; omit \
                         the term"
                    )));
                }
            }
            for pair in row.windows(2) {
                if pair[0].0 == pair[1].0 {
                    return Err(LinearConditioningError::Shape(format!(
                        "functional `{name}`: coordinate {} appears twice",
                        pair[0].0
                    )));
                }
            }
            names.push(name);
            terms.push(row);
        }
        Ok(Self { n_inputs, names, rows: terms })
    }

    /// Functionals from the rows of an aggregate operator, in its declaration order.
    ///
    /// # Errors
    /// [`LinearConditioningError::Shape`] when a row is incomplete (an unobservable window),
    /// naming it, and the refusals of [`Self::from_rows`].
    pub fn from_operator(operator: &AggregateOperator) -> Result<Self, LinearConditioningError> {
        let mut rows = Vec::with_capacity(operator.n_rows());
        for i in 0..operator.n_rows() {
            if !operator.is_complete(i) {
                return Err(LinearConditioningError::Shape(format!(
                    "functional `{}` is an incomplete window and is not observable",
                    operator.names()[i]
                )));
            }
            rows.push((operator.names()[i].clone(), operator.row(i).collect()));
        }
        Self::from_rows(operator.n_inputs(), rows)
    }

    /// Number of coordinates the functionals read.
    #[must_use]
    pub const fn n_inputs(&self) -> usize {
        self.n_inputs
    }

    /// Number of functionals.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.rows.len()
    }

    /// Functional names in declaration order.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Terms of functional `i`, ascending by coordinate.
    ///
    /// # Panics
    /// When `i >= n_rows()`.
    #[must_use]
    pub fn row(&self, i: usize) -> &[(usize, f64)] {
        &self.rows[i]
    }

    /// Stored terms over all rows.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.rows.iter().map(Vec::len).sum()
    }

    /// `out = A x`.
    pub(crate) fn apply(&self, x: &[f64], out: &mut [f64]) {
        for (slot, row) in out.iter_mut().zip(&self.rows) {
            *slot = row.iter().map(|&(column, weight)| weight * x[column]).sum();
        }
    }

    /// Identity of the declaration: coordinate count, then every row in declaration order
    /// with its name and `(coordinate, weight bits)` terms.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut w = CanonicalWriter::new(TAG_FUNCTIONALS);
        w.word(self.n_inputs as u64).word(self.rows.len() as u64);
        for (name, row) in self.names.iter().zip(&self.rows) {
            w.text(name).word(row.len() as u64);
            for &(column, weight) in row {
                w.word(column as u64).real(weight);
            }
        }
        SemanticDigest::from_bytes(w.finish())
    }

    fn check_inputs(&self, n: usize) -> Result<(), LinearConditioningError> {
        if self.n_inputs == n {
            Ok(())
        } else {
            Err(LinearConditioningError::Shape(format!(
                "functionals read {} coordinates but the law has {n}",
                self.n_inputs
            )))
        }
    }
}

// ------------------------------------------------------------- dense helpers

/// Lower Cholesky factor of a symmetric row-major `n x n` matrix. A pivot at most
/// `relative_tolerance * a_jj` fails, returning the column `j`; with tolerance zero a pivot
/// must be strictly positive.
pub(crate) fn cholesky_spd(
    a: &[f64],
    n: usize,
    relative_tolerance: f64,
) -> Result<Vec<f64>, usize> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                let diagonal = a[i * n + i];
                if diagonal <= 0.0 || sum.is_nan() || sum <= relative_tolerance * diagonal {
                    return Err(i);
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Solve `L x = b` in place for a dense lower-triangular `l`.
pub(crate) fn solve_lower(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * b[k];
        }
        b[i] = sum / l[i * n + i];
    }
}

/// Solve `L' x = b` in place for a dense lower-triangular `l`.
pub(crate) fn solve_lower_transpose(l: &[f64], n: usize, b: &mut [f64]) {
    for i in (0..n).rev() {
        let mut sum = b[i];
        for k in i + 1..n {
            sum -= l[k * n + i] * b[k];
        }
        b[i] = sum / l[i * n + i];
    }
}

/// A pivoted Cholesky factorization of a symmetric positive semi-definite matrix, stopped at
/// a declared absolute tolerance on the remaining diagonal.
///
/// `l` is `n x n` row-major with rows in the original order; only the first `rank` columns
/// are used, and the rows of the pivots, in pivot order, form a lower-triangular block. In
/// the pivot order `S = L L'` up to the tolerance.
#[derive(Clone, Debug)]
pub(crate) struct PivotedCholesky {
    n: usize,
    rank: usize,
    pivots: Vec<usize>,
    l: Vec<f64>,
}

/// Pivoted Cholesky of the symmetric `n x n` matrix `s`; the factorization stops when the
/// largest remaining diagonal is at most `tolerance`.
pub(crate) fn pivoted_cholesky(s: &[f64], n: usize, tolerance: f64) -> PivotedCholesky {
    let mut l = vec![0.0_f64; n * n];
    let mut remaining: Vec<f64> = (0..n).map(|i| s[i * n + i]).collect();
    let mut chosen = vec![false; n];
    let mut pivots = Vec::new();
    for j in 0..n {
        let mut best = None;
        let mut best_value = f64::NEG_INFINITY;
        for (i, &value) in remaining.iter().enumerate() {
            if !chosen[i] && value > best_value {
                best_value = value;
                best = Some(i);
            }
        }
        let Some(p) = best else { break };
        if best_value.is_nan() || best_value <= tolerance {
            break;
        }
        let root = best_value.sqrt();
        l[p * n + j] = root;
        chosen[p] = true;
        pivots.push(p);
        for i in 0..n {
            if chosen[i] {
                continue;
            }
            let mut value = s[i * n + p];
            for m in 0..j {
                value -= l[i * n + m] * l[p * n + m];
            }
            let entry = value / root;
            l[i * n + j] = entry;
            remaining[i] -= entry * entry;
        }
    }
    PivotedCholesky { n, rank: pivots.len(), pivots, l }
}

impl PivotedCholesky {
    pub(crate) const fn rank(&self) -> usize {
        self.rank
    }

    pub(crate) fn pivots(&self) -> &[usize] {
        &self.pivots
    }

    fn entry(&self, row: usize, column: usize) -> f64 {
        self.l[row * self.n + column]
    }

    /// Coefficients `z` with `L_top z = v` on the pivot rows, and for every other row the
    /// residual `v_i - L_i z` outside the range (zero at the pivots).
    fn range_solve(&self, v: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut z = vec![0.0_f64; self.rank];
        for a in 0..self.rank {
            let p = self.pivots[a];
            let mut value = v[p];
            for (q, &zq) in z.iter().enumerate().take(a) {
                value -= self.entry(p, q) * zq;
            }
            z[a] = value / self.entry(p, a);
        }
        let mut outside = vec![0.0_f64; self.n];
        let mut is_pivot = vec![false; self.n];
        for &p in &self.pivots {
            is_pivot[p] = true;
        }
        for i in 0..self.n {
            if is_pivot[i] {
                continue;
            }
            let mut value = v[i];
            for (q, &zq) in z.iter().enumerate() {
                value -= self.entry(i, q) * zq;
            }
            outside[i] = value;
        }
        (z, outside)
    }

    /// Solve `S_pp x = b` in place on the `rank` pivot functionals.
    fn solve_pivot_block(&self, b: &mut [f64]) {
        let r = self.rank;
        for a in 0..r {
            let p = self.pivots[a];
            let mut value = b[a];
            for q in 0..a {
                value -= self.entry(p, q) * b[q];
            }
            b[a] = value / self.entry(p, a);
        }
        for a in (0..r).rev() {
            let mut value = b[a];
            for q in a + 1..r {
                value -= self.entry(self.pivots[q], a) * b[q];
            }
            b[a] = value / self.entry(self.pivots[a], a);
        }
    }
}

/// Rank tolerance for a `k x k` matrix whose diagonal terms have the magnitudes `scale`.
fn rank_tolerance(k: usize, scale: &[f64]) -> f64 {
    let largest = scale.iter().copied().fold(0.0_f64, f64::max);
    k as f64 * f64::EPSILON * largest
}

/// Refuse a residual with a component outside the range of the factored matrix.
fn require_consistent(
    factor: &PivotedCholesky,
    outside: &[f64],
    residual_scale: &[f64],
    rank_tolerance: f64,
    names: &[String],
) -> Result<(), LinearConditioningError> {
    let k = outside.len();
    let mut violators = Vec::new();
    let mut worst = 0.0_f64;
    let mut worst_tolerance = 0.0_f64;
    for i in 0..k {
        let tolerance = rank_tolerance.sqrt() + 16.0 * k as f64 * f64::EPSILON * residual_scale[i];
        if outside[i].abs() > tolerance || outside[i].is_nan() {
            violators.push(names[i].clone());
            if outside[i].abs() >= worst || outside[i].is_nan() {
                worst = outside[i].abs();
                worst_tolerance = tolerance;
            }
        }
    }
    if violators.is_empty() {
        return Ok(());
    }
    Err(LinearConditioningError::ImpossibleEvidence {
        functionals: violators,
        dependent_on: factor.pivots.iter().map(|&p| names[p].clone()).collect(),
        residual: worst,
        tolerance: worst_tolerance,
    })
}

fn cube(a: usize, b: usize, c: usize) -> u128 {
    (a as u128).saturating_mul(b as u128).saturating_mul(c as u128)
}

// -------------------------------------------------------------- exact Gaussian

/// The Gaussian law after conditioning on linear functionals.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearConditioned {
    mean: Vec<f64>,
    covariance: Vec<f64>,
    rank: usize,
    pivots: Vec<usize>,
    log_evidence_density: f64,
    rank_tolerance: f64,
    identity: SemanticDigest,
}

impl LinearConditioned {
    /// Posterior mean over the law's coordinates.
    #[must_use]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Row-major posterior covariance, symmetrised.
    #[must_use]
    pub fn covariance(&self) -> &[f64] {
        &self.covariance
    }

    /// Rank of `S = A Sigma A' + R`: the number of independent functionals the evidence held.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Indices (declaration order) of the functionals the evidence was reduced to.
    #[must_use]
    pub fn pivots(&self) -> &[usize] {
        &self.pivots
    }

    /// Log density of the evidence on the range of `S` (pseudo-determinant form).
    #[must_use]
    pub const fn log_evidence_density(&self) -> f64 {
        self.log_evidence_density
    }

    /// The absolute tolerance on the remaining diagonal that decided the rank.
    #[must_use]
    pub const fn rank_tolerance(&self) -> f64 {
        self.rank_tolerance
    }

    /// Identity of the conditioned law: the base law's identity, the functionals' identity
    /// and the evidence bits (values and noise variances).
    #[must_use]
    pub const fn identity(&self) -> SemanticDigest {
        self.identity
    }
}

/// Condition `N(mean, covariance)` on `y = A x + e`, `e ~ N(0, diag(noise_variance))`.
///
/// `covariance` is row-major `n x n`. `values` holds one value per functional in declaration
/// order; `noise_variance` is `None` for exact values, otherwise one non-negative variance
/// per functional. `base_identity` is the identity of the base law and enters the result's
/// identity unchanged.
///
/// # Errors
/// Shape, finiteness and symmetry refusals; [`LinearConditioningError::InvalidNoise`];
/// [`LinearConditioningError::ImpossibleEvidence`] when the values are not reproducible from
/// the independent functionals; [`LinearConditioningError::Admission`] when the work or
/// bytes are not admitted or the context is cancelled.
pub fn condition_gaussian_linear(
    mean: &[f64],
    covariance: &[f64],
    base_identity: &SemanticDigest,
    functionals: &LinearFunctionals,
    values: &[f64],
    noise_variance: Option<&[f64]>,
    ctx: &ExecutionContext,
) -> Result<LinearConditioned, LinearConditioningError> {
    let n = mean.len();
    let k = functionals.n_rows();
    functionals.check_inputs(n)?;
    if n.checked_mul(n) != Some(covariance.len()) {
        return Err(LinearConditioningError::Shape(format!(
            "covariance has {} entries for {n} coordinates",
            covariance.len()
        )));
    }
    if values.len() != k || noise_variance.is_some_and(|v| v.len() != k) {
        return Err(LinearConditioningError::Shape(format!(
            "{k} functionals need {k} values and {k} noise variances"
        )));
    }
    if mean.iter().chain(covariance).any(|v| !v.is_finite()) {
        return Err(LinearConditioningError::NotFinite("the base mean or covariance".into()));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(LinearConditioningError::NotFinite("an evidence value".into()));
    }
    if let Some(noise) = noise_variance {
        for (i, &variance) in noise.iter().enumerate() {
            if !variance.is_finite() || variance < 0.0 {
                return Err(LinearConditioningError::InvalidNoise {
                    functional: functionals.names[i].clone(),
                    variance,
                });
            }
        }
    }
    let largest = covariance.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let symmetry_tolerance = 8.0 * n as f64 * f64::EPSILON * largest;
    for i in 0..n {
        for j in 0..i {
            let difference = (covariance[i * n + j] - covariance[j * n + i]).abs();
            if difference > symmetry_tolerance {
                return Err(LinearConditioningError::NotSymmetric {
                    row: i,
                    column: j,
                    difference,
                });
            }
        }
    }
    let nnz = functionals.nnz();
    let work = cube(nnz, n, 1)
        .saturating_add(cube(k, nnz, 1))
        .saturating_add(cube(k, k, k))
        .saturating_add(cube(k, k, n))
        .saturating_add(cube(n, n, k));
    let cells = cube(k, n, 2)
        .saturating_add(cube(k, k, 2))
        .saturating_add(cube(n, n, 2))
        .saturating_add(cube(n, 1, 2));
    let _lease = admit_kernel(ctx, work, cells)?;

    // A Sigma, one row per functional.
    let mut a_sigma = vec![0.0_f64; k * n];
    for j in 0..k {
        poll(ctx)?;
        for &(coordinate, weight) in functionals.row(j) {
            let source = &covariance[coordinate * n..(coordinate + 1) * n];
            for (slot, &value) in a_sigma[j * n..(j + 1) * n].iter_mut().zip(source) {
                *slot += weight * value;
            }
        }
    }
    // S = A Sigma A' + R, with the magnitude of the terms that formed each diagonal.
    let mut s = vec![0.0_f64; k * k];
    let mut scale = vec![0.0_f64; k];
    for i in 0..k {
        poll(ctx)?;
        for j in 0..k {
            s[i * k + j] = functionals
                .row(j)
                .iter()
                .map(|&(coordinate, weight)| weight * a_sigma[i * n + coordinate])
                .sum();
        }
        let row = functionals.row(i);
        let mut magnitude = 0.0;
        for &(a, wa) in row {
            for &(b, wb) in row {
                magnitude += wa.abs() * covariance[a * n + b].abs() * wb.abs();
            }
        }
        scale[i] = magnitude + noise_variance.map_or(0.0, |noise| noise[i]);
    }
    for i in 0..k {
        for j in 0..i {
            let average = 0.5 * (s[i * k + j] + s[j * k + i]);
            s[i * k + j] = average;
            s[j * k + i] = average;
        }
        if let Some(noise) = noise_variance {
            s[i * k + i] += noise[i];
        }
    }
    let tolerance = rank_tolerance(k, &scale);
    let factor = pivoted_cholesky(&s, k, tolerance);
    let rank = factor.rank();

    // Residual y - A mu and its size.
    let mut a_mu = vec![0.0_f64; k];
    functionals.apply(mean, &mut a_mu);
    let residual: Vec<f64> = values.iter().zip(&a_mu).map(|(y, m)| y - m).collect();
    let residual_scale: Vec<f64> = (0..k)
        .map(|i| {
            values[i].abs()
                + functionals
                    .row(i)
                    .iter()
                    .map(|&(coordinate, weight)| weight.abs() * mean[coordinate].abs())
                    .sum::<f64>()
        })
        .collect();
    let (z, outside) = factor.range_solve(&residual);
    require_consistent(&factor, &outside, &residual_scale, tolerance, functionals.names())?;

    // Evidence density on the range: pseudo-determinant of S is det(L'L).
    let mut gram = vec![0.0_f64; rank * rank];
    for a in 0..rank {
        for b in 0..=a {
            let mut sum = 0.0;
            for i in 0..k {
                sum += factor.entry(i, a) * factor.entry(i, b);
            }
            gram[a * rank + b] = sum;
            gram[b * rank + a] = sum;
        }
    }
    let log_pdet = if rank == 0 {
        0.0
    } else {
        let g = cholesky_spd(&gram, rank, 0.0).map_err(|_| {
            LinearConditioningError::Numerical(
                "the retained evidence directions are numerically dependent".into(),
            )
        })?;
        2.0 * (0..rank).map(|i| g[i * rank + i].ln()).sum::<f64>()
    };
    let mahalanobis: f64 = z.iter().map(|v| v * v).sum();
    let log_evidence_density = -0.5 * (rank as f64 * ln_two_pi() + log_pdet + mahalanobis);

    // Posterior from the pivot functionals: B = L_top^-1 (A Sigma)_pivots.
    let mut b = vec![0.0_f64; rank * n];
    for a in 0..rank {
        poll(ctx)?;
        let p = factor.pivots()[a];
        let mut row: Vec<f64> = a_sigma[p * n..(p + 1) * n].to_vec();
        for q in 0..a {
            let coefficient = factor.entry(p, q);
            for (slot, &value) in row.iter_mut().zip(&b[q * n..(q + 1) * n]) {
                *slot -= coefficient * value;
            }
        }
        let pivot = factor.entry(p, a);
        for (slot, &value) in b[a * n..(a + 1) * n].iter_mut().zip(&row) {
            *slot = value / pivot;
        }
    }
    let mut posterior_mean = mean.to_vec();
    for a in 0..rank {
        for (slot, &value) in posterior_mean.iter_mut().zip(&b[a * n..(a + 1) * n]) {
            *slot += value * z[a];
        }
    }
    let mut posterior_covariance = vec![0.0_f64; n * n];
    for c in 0..n {
        poll(ctx)?;
        for d in 0..=c {
            let mut value = covariance[c * n + d];
            for a in 0..rank {
                value -= b[a * n + c] * b[a * n + d];
            }
            posterior_covariance[c * n + d] = value;
            posterior_covariance[d * n + c] = value;
        }
    }
    if posterior_mean.iter().chain(&posterior_covariance).any(|v| !v.is_finite())
        || !log_evidence_density.is_finite()
    {
        return Err(LinearConditioningError::Numerical(
            "the conditioned law is not representable as finite numbers".into(),
        ));
    }

    let mut w = CanonicalWriter::new(TAG_CONDITIONED);
    w.bytes(base_identity.as_bytes()).bytes(functionals.identity().as_bytes()).reals(values);
    match noise_variance {
        Some(noise) => w.presence(true).reals(noise),
        None => w.presence(false),
    };
    Ok(LinearConditioned {
        mean: posterior_mean,
        covariance: posterior_covariance,
        rank,
        pivots: factor.pivots().to_vec(),
        log_evidence_density,
        rank_tolerance: tolerance,
        identity: SemanticDigest::from_bytes(w.finish()),
    })
}

// ----------------------------------------------------------- weighted draws

/// What the evidence weight estimates.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum EvidenceEstimate {
    /// Interval evidence: the fraction of draws that satisfy it and its binomial standard
    /// error.
    Probability {
        /// Accepted draws over all draws.
        estimate: f64,
        /// `sqrt(p (1 - p) / N)`.
        standard_error: f64,
    },
    /// Value evidence with declared noise: the log of the mean likelihood over the draws,
    /// the importance estimate of the marginal likelihood of the values.
    LogMarginalLikelihood {
        /// The estimate.
        estimate: f64,
    },
}

/// Self-normalised importance summaries of a draw law under evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedDraws {
    weights: Vec<f64>,
    effective_sample_size: f64,
    target_names: Vec<String>,
    means: Vec<f64>,
    variances: Vec<f64>,
    standard_errors: Vec<f64>,
    evidence: EvidenceEstimate,
}

impl WeightedDraws {
    /// Normalised weight of every draw; they sum to one.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// `(sum w)^2 / sum w^2` over the unnormalised weights.
    #[must_use]
    pub const fn effective_sample_size(&self) -> f64 {
        self.effective_sample_size
    }

    /// Names of the summarised target functionals.
    #[must_use]
    pub fn target_names(&self) -> &[String] {
        &self.target_names
    }

    /// Weighted mean of every target.
    #[must_use]
    pub fn means(&self) -> &[f64] {
        &self.means
    }

    /// Weighted (population) variance of every target.
    #[must_use]
    pub fn variances(&self) -> &[f64] {
        &self.variances
    }

    /// Self-normalised Monte Carlo standard error of every mean:
    /// `sqrt(sum w_i^2 (g_i - mean)^2) / sum w_i` (unnormalised weights).
    #[must_use]
    pub fn standard_errors(&self) -> &[f64] {
        &self.standard_errors
    }

    /// The evidence estimate that came with the weights.
    #[must_use]
    pub const fn evidence(&self) -> EvidenceEstimate {
        self.evidence
    }
}

fn summarise(
    law: &DrawLaw<'_>,
    weights: Vec<f64>,
    targets: &LinearFunctionals,
    evidence: EvidenceEstimate,
    ctx: &ExecutionContext,
) -> Result<WeightedDraws, LinearConditioningError> {
    let t = targets.n_rows();
    let total: f64 = weights.iter().sum();
    let squares: f64 = weights.iter().map(|w| w * w).sum();
    let mut values = vec![0.0_f64; t];
    let mut means = vec![0.0_f64; t];
    for (i, &weight) in weights.iter().enumerate() {
        poll(ctx)?;
        if weight <= 0.0 {
            continue;
        }
        targets.apply(law.draw(i), &mut values);
        for (slot, &value) in means.iter_mut().zip(&values) {
            *slot += weight * value;
        }
    }
    for slot in &mut means {
        *slot /= total;
    }
    let mut variances = vec![0.0_f64; t];
    let mut standard_errors = vec![0.0_f64; t];
    for (i, &weight) in weights.iter().enumerate() {
        poll(ctx)?;
        if weight <= 0.0 {
            continue;
        }
        targets.apply(law.draw(i), &mut values);
        for j in 0..t {
            let deviation = values[j] - means[j];
            variances[j] += weight * deviation * deviation;
            standard_errors[j] += weight * weight * deviation * deviation;
        }
    }
    for j in 0..t {
        variances[j] /= total;
        standard_errors[j] = standard_errors[j].sqrt() / total;
    }
    Ok(WeightedDraws {
        weights: weights.iter().map(|w| w / total).collect(),
        effective_sample_size: total * total / squares,
        target_names: targets.names.clone(),
        means,
        variances,
        standard_errors,
        evidence,
    })
}

fn draw_admission(
    law: &DrawLaw<'_>,
    evidence: &LinearFunctionals,
    targets: &LinearFunctionals,
    ctx: &ExecutionContext,
) -> Result<AdmissionLease, LinearConditioningError> {
    evidence.check_inputs(law.n_coords)?;
    targets.check_inputs(law.n_coords)?;
    let per_draw = (evidence.nnz() as u128).saturating_add(targets.nnz() as u128).max(1);
    let work = (law.n_draws as u128).saturating_mul(per_draw).saturating_mul(3);
    let cells = (law.n_draws as u128)
        .saturating_mul(2)
        .saturating_add((evidence.n_rows() + 3 * targets.n_rows()) as u128);
    Ok(admit_kernel(ctx, work, cells)?)
}

/// Condition draws on interval evidence `lower_j <= (A x)_j <= upper_j` for every evidence
/// functional `j` (a bound may be infinite), by 0/1 importance weights, and summarise the
/// `targets` under the accepted draws.
///
/// # Errors
/// [`LinearConditioningError::NoAcceptedDraws`] when no draw satisfies the evidence, with the
/// evidence probability bound `1 / N`; shape refusals; admission refusals.
pub fn condition_draws_on_intervals(
    law: &DrawLaw<'_>,
    evidence: &LinearFunctionals,
    bounds: &[(f64, f64)],
    targets: &LinearFunctionals,
    ctx: &ExecutionContext,
) -> Result<WeightedDraws, LinearConditioningError> {
    let _lease = draw_admission(law, evidence, targets, ctx)?;
    if bounds.len() != evidence.n_rows() {
        return Err(LinearConditioningError::Shape(format!(
            "{} bounds for {} functionals",
            bounds.len(),
            evidence.n_rows()
        )));
    }
    for (i, &(lower, upper)) in bounds.iter().enumerate() {
        if lower.is_nan() || upper.is_nan() || lower > upper {
            return Err(LinearConditioningError::Shape(format!(
                "functional `{}`: the interval [{lower}, {upper}] is empty or not a number",
                evidence.names[i]
            )));
        }
    }
    let mut observed = vec![0.0_f64; evidence.n_rows()];
    let mut weights = vec![0.0_f64; law.n_draws];
    let mut accepted = 0usize;
    for (i, slot) in weights.iter_mut().enumerate() {
        poll(ctx)?;
        evidence.apply(law.draw(i), &mut observed);
        if observed.iter().zip(bounds).all(|(&v, &(lo, hi))| v >= lo && v <= hi) {
            *slot = 1.0;
            accepted += 1;
        }
    }
    if accepted == 0 {
        return Err(LinearConditioningError::NoAcceptedDraws {
            n_draws: law.n_draws,
            probability_bound: 1.0 / law.n_draws as f64,
        });
    }
    let p = accepted as f64 / law.n_draws as f64;
    let evidence_estimate = EvidenceEstimate::Probability {
        estimate: p,
        standard_error: (p * (1.0 - p) / law.n_draws as f64).sqrt(),
    };
    summarise(law, weights, targets, evidence_estimate, ctx)
}

/// Condition draws on value evidence `y = A x + e`, `e ~ N(0, diag(noise_variance))` with
/// every variance positive, by likelihood weights `exp(-(y - A x_i)^2 / 2R)` evaluated in
/// log space, and summarise the `targets`.
///
/// # Errors
/// [`LinearConditioningError::ZeroNoiseLikelihood`] for a zero noise variance;
/// [`LinearConditioningError::InvalidNoise`]; shape and admission refusals.
pub fn condition_draws_on_values(
    law: &DrawLaw<'_>,
    evidence: &LinearFunctionals,
    values: &[f64],
    noise_variance: &[f64],
    targets: &LinearFunctionals,
    ctx: &ExecutionContext,
) -> Result<WeightedDraws, LinearConditioningError> {
    let _lease = draw_admission(law, evidence, targets, ctx)?;
    let k = evidence.n_rows();
    if values.len() != k || noise_variance.len() != k {
        return Err(LinearConditioningError::Shape(format!(
            "{k} functionals need {k} values and {k} noise variances"
        )));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(LinearConditioningError::NotFinite("an evidence value".into()));
    }
    for (i, &variance) in noise_variance.iter().enumerate() {
        if !variance.is_finite() || variance < 0.0 {
            return Err(LinearConditioningError::InvalidNoise {
                functional: evidence.names[i].clone(),
                variance,
            });
        }
        if variance.abs() <= 0.0 {
            return Err(LinearConditioningError::ZeroNoiseLikelihood {
                functional: evidence.names[i].clone(),
            });
        }
    }
    let mut observed = vec![0.0_f64; k];
    let mut log_weights = vec![0.0_f64; law.n_draws];
    for (i, slot) in log_weights.iter_mut().enumerate() {
        poll(ctx)?;
        evidence.apply(law.draw(i), &mut observed);
        *slot = -observed
            .iter()
            .zip(values)
            .zip(noise_variance)
            .map(|((o, y), r)| (y - o) * (y - o) / (2.0 * r))
            .sum::<f64>();
    }
    let top = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = log_weights.iter().map(|lw| (lw - top).exp()).collect();
    let total: f64 = weights.iter().sum();
    let constant: f64 = -0.5 * noise_variance.iter().map(|r| ln_two_pi() + r.ln()).sum::<f64>();
    let estimate = constant + top + total.ln() - (law.n_draws as f64).ln();
    summarise(law, weights, targets, EvidenceEstimate::LogMarginalLikelihood { estimate }, ctx)
}

// ------------------------------------------------------------ linear update

/// What a linearly updated draw set is, so that it is never read as an exact conditional.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum UpdateLabel {
    /// Draws moved by the Gaussian-linear update built from their own sample covariance. Exact
    /// when the law is Gaussian; for any other law the bias is not estimated.
    GaussianLinearApproximation,
}

/// Draws after the Gaussian-linear update, with the batch-means error of the target means.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearUpdate {
    label: UpdateLabel,
    draws: Vec<f64>,
    n_draws: usize,
    n_coords: usize,
    rank: usize,
    target_names: Vec<String>,
    means: Vec<f64>,
    standard_errors: Vec<f64>,
    n_batches: usize,
}

impl LinearUpdate {
    /// The label every consumer must carry with these draws.
    #[must_use]
    pub const fn label(&self) -> UpdateLabel {
        self.label
    }

    /// Updated draws, row-major `n_draws x n_coords`.
    #[must_use]
    pub fn draws(&self) -> &[f64] {
        &self.draws
    }

    /// Number of draws.
    #[must_use]
    pub const fn n_draws(&self) -> usize {
        self.n_draws
    }

    /// Number of coordinates.
    #[must_use]
    pub const fn n_coords(&self) -> usize {
        self.n_coords
    }

    /// Rank of the sample covariance of the functionals plus noise.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Names of the summarised target functionals.
    #[must_use]
    pub fn target_names(&self) -> &[String] {
        &self.target_names
    }

    /// Mean of every target over the updated draws.
    #[must_use]
    pub fn means(&self) -> &[f64] {
        &self.means
    }

    /// Batch-means standard error of every target mean. It measures the spread of the draws;
    /// it does not include the error of the sample covariance that defined the update, nor
    /// the bias of the linear approximation for a non-Gaussian law.
    #[must_use]
    pub fn standard_errors(&self) -> &[f64] {
        &self.standard_errors
    }

    /// Number of contiguous batches the draws were split into.
    #[must_use]
    pub const fn n_batches(&self) -> usize {
        self.n_batches
    }
}

/// The Gaussian-linear update of draws for value evidence `y = A x + e`:
/// `x_i' = x_i + C_xo (C_oo + R)^+ (y - A x_i - e_i)`, with `C` the draws' sample covariance
/// (denominator `N - 1`) and `e_i` the supplied noise draw.
///
/// `noise_variance` is `None` or all zero for exact values; otherwise `perturbations`
/// (`N x k`, draws of `N(0, R)` made by the caller) are required. For a redundant set of
/// functionals the update uses the independent ones, and values the draws' sample covariance
/// cannot reproduce are refused.
///
/// The result is labelled [`UpdateLabel::GaussianLinearApproximation`]. The bias a
/// non-Gaussian law adds is not estimated here.
///
/// # Errors
/// Shape and admission refusals; [`LinearConditioningError::InvalidNoise`];
/// [`LinearConditioningError::ImpossibleEvidence`] for values outside the range of the
/// sample covariance; fewer than two draws.
pub fn gaussian_linear_update(
    law: &DrawLaw<'_>,
    evidence: &LinearFunctionals,
    values: &[f64],
    noise_variance: Option<&[f64]>,
    perturbations: Option<&[f64]>,
    targets: &LinearFunctionals,
    ctx: &ExecutionContext,
) -> Result<LinearUpdate, LinearConditioningError> {
    let (big_n, n, k) = (law.n_draws, law.n_coords, evidence.n_rows());
    evidence.check_inputs(n)?;
    targets.check_inputs(n)?;
    if big_n < 2 {
        return Err(LinearConditioningError::Shape(
            "the linear update needs at least two draws".into(),
        ));
    }
    if values.len() != k || noise_variance.is_some_and(|v| v.len() != k) {
        return Err(LinearConditioningError::Shape(format!(
            "{k} functionals need {k} values and {k} noise variances"
        )));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(LinearConditioningError::NotFinite("an evidence value".into()));
    }
    let mut noisy = false;
    if let Some(noise) = noise_variance {
        for (i, &variance) in noise.iter().enumerate() {
            if !variance.is_finite() || variance < 0.0 {
                return Err(LinearConditioningError::InvalidNoise {
                    functional: evidence.names[i].clone(),
                    variance,
                });
            }
            noisy |= variance > 0.0;
        }
    }
    if noisy {
        match perturbations {
            Some(p) if p.len() == big_n * k && p.iter().all(|v| v.is_finite()) => {}
            _ => {
                return Err(LinearConditioningError::Shape(format!(
                    "noise variance above zero needs {big_n} x {k} finite perturbation draws"
                )));
            }
        }
    }
    let work = cube(big_n, n, k)
        .saturating_add(cube(big_n, k, k))
        .saturating_add(cube(n, k, k))
        .saturating_add(cube(big_n, n, k))
        .saturating_add(cube(big_n, evidence.nnz() + targets.nnz(), 1));
    let cells = cube(big_n, n, 1)
        .saturating_add(cube(big_n, k, 1))
        .saturating_add(cube(n, k, 2))
        .saturating_add(cube(k, k, 2))
        .saturating_add(cube(n, 2, 1));
    let _lease = admit_kernel(ctx, work, cells)?;

    // Functional values of every draw and the sample means.
    let mut observed = vec![0.0_f64; big_n * k];
    let mut mean_x = vec![0.0_f64; n];
    let mut mean_o = vec![0.0_f64; k];
    for i in 0..big_n {
        poll(ctx)?;
        evidence.apply(law.draw(i), &mut observed[i * k..(i + 1) * k]);
        for (slot, &value) in mean_x.iter_mut().zip(law.draw(i)) {
            *slot += value;
        }
        for (slot, &value) in mean_o.iter_mut().zip(&observed[i * k..(i + 1) * k]) {
            *slot += value;
        }
    }
    for slot in mean_x.iter_mut().chain(&mut mean_o) {
        *slot /= big_n as f64;
    }
    let denominator = (big_n - 1) as f64;
    let mut c_xo = vec![0.0_f64; n * k];
    let mut c_oo = vec![0.0_f64; k * k];
    for i in 0..big_n {
        poll(ctx)?;
        let x = law.draw(i);
        let o = &observed[i * k..(i + 1) * k];
        for (c, &xc) in x.iter().enumerate() {
            let dx = xc - mean_x[c];
            for j in 0..k {
                c_xo[c * k + j] += dx * (o[j] - mean_o[j]);
            }
        }
        for a in 0..k {
            let da = o[a] - mean_o[a];
            for b in 0..=a {
                c_oo[a * k + b] += da * (o[b] - mean_o[b]);
            }
        }
    }
    for slot in c_xo.iter_mut().chain(&mut c_oo) {
        *slot /= denominator;
    }
    for a in 0..k {
        for b in 0..a {
            c_oo[b * k + a] = c_oo[a * k + b];
        }
    }
    let mut s = c_oo;
    let mut scale = vec![0.0_f64; k];
    for a in 0..k {
        scale[a] = s[a * k + a];
        if let Some(noise) = noise_variance {
            s[a * k + a] += noise[a];
            scale[a] += noise[a];
        }
    }
    let tolerance = (k + big_n) as f64 * f64::EPSILON * scale.iter().copied().fold(0.0, f64::max);
    let factor = pivoted_cholesky(&s, k, tolerance);
    let rank = factor.rank();
    let residual: Vec<f64> = values.iter().zip(&mean_o).map(|(y, o)| y - o).collect();
    let residual_scale: Vec<f64> = (0..k)
        .map(|i| {
            values[i].abs()
                + evidence
                    .row(i)
                    .iter()
                    .map(|&(coordinate, weight)| weight.abs() * mean_x[coordinate].abs())
                    .sum::<f64>()
        })
        .collect();
    let (_, outside) = factor.range_solve(&residual);
    require_consistent(&factor, &outside, &residual_scale, tolerance, evidence.names())?;

    // Gain D = C_xo[:, pivots] S_pp^-1, one row per coordinate.
    let mut gain = vec![0.0_f64; n * rank];
    let mut row = vec![0.0_f64; rank];
    for c in 0..n {
        poll(ctx)?;
        for (slot, &p) in row.iter_mut().zip(factor.pivots()) {
            *slot = c_xo[c * k + p];
        }
        factor.solve_pivot_block(&mut row);
        gain[c * rank..(c + 1) * rank].copy_from_slice(&row);
    }
    let mut updated = vec![0.0_f64; big_n * n];
    let mut innovation = vec![0.0_f64; rank];
    for i in 0..big_n {
        poll(ctx)?;
        let o = &observed[i * k..(i + 1) * k];
        for (slot, &p) in innovation.iter_mut().zip(factor.pivots()) {
            let noise_draw = perturbations.filter(|_| noisy).map_or(0.0, |e| e[i * k + p]);
            *slot = values[p] - o[p] - noise_draw;
        }
        for (c, &x) in law.draw(i).iter().enumerate() {
            let step: f64 =
                gain[c * rank..(c + 1) * rank].iter().zip(&innovation).map(|(g, v)| g * v).sum();
            updated[i * n + c] = x + step;
        }
    }
    if updated.iter().any(|v| !v.is_finite()) {
        return Err(LinearConditioningError::Numerical(
            "the updated draws are not representable as finite numbers".into(),
        ));
    }

    // Batch means of the targets over contiguous batches of the updated draws.
    let t = targets.n_rows();
    let n_batches = ((big_n as f64).sqrt().floor() as usize).clamp(2, big_n);
    let mut counts = vec![0usize; n_batches];
    let mut sums = vec![0.0_f64; n_batches * t];
    let mut values_t = vec![0.0_f64; t];
    for i in 0..big_n {
        poll(ctx)?;
        let batch = i * n_batches / big_n;
        counts[batch] += 1;
        targets.apply(&updated[i * n..(i + 1) * n], &mut values_t);
        for (slot, &v) in sums[batch * t..(batch + 1) * t].iter_mut().zip(&values_t) {
            *slot += v;
        }
    }
    let mut means = vec![0.0_f64; t];
    let mut standard_errors = vec![0.0_f64; t];
    for j in 0..t {
        let batch_means: Vec<f64> =
            (0..n_batches).map(|b| sums[b * t + j] / counts[b] as f64).collect();
        let overall = (0..n_batches).map(|b| sums[b * t + j]).sum::<f64>() / big_n as f64;
        let centre = batch_means.iter().sum::<f64>() / n_batches as f64;
        let spread: f64 = batch_means.iter().map(|m| (m - centre) * (m - centre)).sum();
        means[j] = overall;
        standard_errors[j] = (spread / (n_batches - 1) as f64 / n_batches as f64).sqrt();
    }
    Ok(LinearUpdate {
        label: UpdateLabel::GaussianLinearApproximation,
        draws: updated,
        n_draws: big_n,
        n_coords: n,
        rank,
        target_names: targets.names.clone(),
        means,
        standard_errors,
        n_batches,
    })
}

#[cfg(test)]
mod tests {
    use super::super::ComposedLinearGaussian;
    use super::super::descriptor::{
        ComposedModelSpec, Domain, MechanismContext, MechanismDescriptor, MechanismForm,
        MechanismOrigin, MechanismProvenance, ParentBinding, PosteriorDependence,
    };
    use super::*;
    use crate::aggregate::{EdgePolicy, RowKind, WindowSpec};

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(1)
    }

    fn functionals(n: usize, rows: &[(&str, &[(usize, f64)])]) -> LinearFunctionals {
        LinearFunctionals::from_rows(
            n,
            rows.iter().map(|(name, terms)| ((*name).to_owned(), terms.to_vec())).collect(),
        )
        .expect("valid functionals")
    }

    fn digest() -> SemanticDigest {
        SemanticDigest::from_bytes([7; 32])
    }

    fn close(a: f64, b: f64, tolerance: f64) {
        assert!((a - b).abs() <= tolerance, "{a} differs from {b} by more than {tolerance}");
    }

    fn normal_log_density(x: f64, mean: f64, variance: f64) -> f64 {
        -0.5 * (ln_two_pi() + variance.ln() + (x - mean) * (x - mean) / variance)
    }

    fn condition_unit_pair(
        sum_value: f64,
        noise: Option<&[f64]>,
    ) -> Result<LinearConditioned, LinearConditioningError> {
        let sum = functionals(2, &[("sum", &[(0, 1.0), (1, 1.0)])]);
        condition_gaussian_linear(
            &[0.0, 0.0],
            &[1.0, 0.0, 0.0, 1.0],
            &digest(),
            &sum,
            &[sum_value],
            noise,
            &ctx(),
        )
    }

    // Catches a wrong gain: independent unit normals, S = 2, Sigma A' = (1, 1)'. With
    // X1 + X2 = s the mean is (s/2, s/2) and the covariance is I - (1,1)'(1,1)/2, that is
    // variance 1/2 and covariance -1/2. The density of s is N(0, 2).
    #[test]
    fn the_sum_of_two_unit_normals_splits_the_evidence_equally() {
        let result = condition_unit_pair(2.0, None).expect("conditions");
        assert_eq!(result.rank(), 1);
        close(result.mean()[0], 1.0, 1e-14);
        close(result.mean()[1], 1.0, 1e-14);
        close(result.covariance()[0], 0.5, 1e-14);
        close(result.covariance()[3], 0.5, 1e-14);
        close(result.covariance()[1], -0.5, 1e-14);
        close(result.covariance()[2], -0.5, 1e-14);
        close(result.log_evidence_density(), normal_log_density(2.0, 0.0, 2.0), 1e-13);
    }

    // Catches a dropped noise term: S = 2 + v, so Var(X1 | s) = 1 - 1/(2 + v), the
    // covariance is -1/(2 + v) and the mean is s/(2 + v). With v = 0.5: 0.6, -0.4, 0.8.
    #[test]
    fn observation_noise_widens_the_posterior() {
        let result = condition_unit_pair(2.0, Some(&[0.5])).expect("conditions");
        close(result.covariance()[0], 0.6, 1e-14);
        close(result.covariance()[1], -0.4, 1e-14);
        close(result.mean()[0], 0.8, 1e-14);
        close(result.log_evidence_density(), normal_log_density(2.0, 0.0, 2.5), 1e-13);
    }

    // Catches a mismatch with the existing whole-coordinate conditioning: Y = 0.5 X + noise
    // (sigma 1) has covariance [[1, .5], [.5, 1.25]]; conditioning on Y = 1 through a
    // coordinate functional must give what `JointGaussian::condition` gives.
    #[test]
    fn a_coordinate_functional_reproduces_whole_coordinate_conditioning() {
        fn descriptor(name: &str, sigma: f64, parent: Option<(&str, f64)>) -> MechanismDescriptor {
            let context = MechanismContext { population: "pop".into(), regime: "obs".into() };
            MechanismDescriptor {
                variable: name.into(),
                form: MechanismForm::LinearGaussian {
                    intercept: 0.0,
                    sigma,
                    coefficients: parent.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
                },
                parents: parent
                    .iter()
                    .map(|(p, _)| ParentBinding {
                        variable: (*p).into(),
                        units: "u".into(),
                        transform: "identity".into(),
                        domain: Domain::Real,
                    })
                    .collect(),
                conditioning_set: parent.iter().map(|(p, _)| (*p).to_owned()).collect(),
                output_units: "u".into(),
                output_transform: "identity".into(),
                output_support: Domain::Real,
                context: context.clone(),
                provenance: MechanismProvenance {
                    origin: MechanismOrigin::Fitted,
                    artifact_id: format!("fit:{name}"),
                    evidence_id: format!("data:{name}"),
                },
                latents: Vec::new(),
                uncertainty: None,
            }
        }
        let spec = ComposedModelSpec {
            target: MechanismContext { population: "pop".into(), regime: "obs".into() },
            mechanisms: vec![descriptor("X", 1.0, None), descriptor("Y", 1.0, Some(("X", 0.5)))],
            edges: vec![("X".into(), "Y".into())],
            invariances: Vec::new(),
            selection_diagrams: Vec::new(),
            dependence: PosteriorDependence::IndependentByDesign {
                justification: "disjoint evidence".into(),
            },
            admit_declared_mechanisms: false,
        };
        let model = ComposedLinearGaussian::compile(&spec).expect("compiles");
        let law = model.law(&[]).expect("law");
        assert_eq!(law.variables(), ["X".to_owned(), "Y".to_owned()]);
        let reference = law.condition(&[("Y", 1.0)]).expect("reference");
        let y = functionals(2, &[("Y", &[(1, 1.0)])]);
        let mine = condition_gaussian_linear(
            law.mean(),
            law.covariance_matrix(),
            &digest(),
            &y,
            &[1.0],
            None,
            &ctx(),
        )
        .expect("conditions");
        // Mean of X given Y = 1 is 0.5 / 1.25 = 0.4; variance 1 - 0.25 / 1.25 = 0.8.
        close(mine.mean()[0], reference.mean()[0], 1e-13);
        close(mine.mean()[0], 0.4, 1e-13);
        close(mine.covariance()[0], reference.covariance_matrix()[0], 1e-13);
        close(mine.covariance()[0], 0.8, 1e-13);
        close(mine.log_evidence_density(), reference.evidence_log_density(), 1e-13);
        close(mine.mean()[1], 1.0, 1e-13);
        close(mine.covariance()[3], 0.0, 1e-13);
    }

    // Catches a blanket refusal of a redundant set: (X1, 2 X1) with the consistent values
    // (0.7, 1.4) has rank 1 and the posterior of the single functional X1 = 0.7.
    #[test]
    fn a_redundant_consistent_pair_has_rank_one_and_the_single_posterior() {
        let pair = functionals(2, &[("a", &[(0, 1.0)]), ("b", &[(0, 2.0)])]);
        let single = functionals(2, &[("a", &[(0, 1.0)])]);
        let (mean, covariance) = ([0.0, 0.0], [1.0, 0.0, 0.0, 1.0]);
        let both = condition_gaussian_linear(
            &mean,
            &covariance,
            &digest(),
            &pair,
            &[0.7, 1.4],
            None,
            &ctx(),
        )
        .expect("redundant but consistent");
        let one =
            condition_gaussian_linear(&mean, &covariance, &digest(), &single, &[0.7], None, &ctx())
                .expect("single");
        assert_eq!(both.rank(), 1);
        for (a, b) in both.mean().iter().zip(one.mean()) {
            close(*a, *b, 1e-14);
        }
        for (a, b) in both.covariance().iter().zip(one.covariance()) {
            close(*a, *b, 1e-14);
        }
        close(both.mean()[0], 0.7, 1e-14);
        close(both.covariance()[0], 0.0, 1e-14);
    }

    // Catches a missing consistency check: (0.7, 1.5) cannot hold for (X1, 2 X1).
    #[test]
    fn an_inconsistent_redundant_pair_is_refused_naming_a_functional() {
        let pair = functionals(2, &[("a", &[(0, 1.0)]), ("b", &[(0, 2.0)])]);
        let error = condition_gaussian_linear(
            &[0.0, 0.0],
            &[1.0, 0.0, 0.0, 1.0],
            &digest(),
            &pair,
            &[0.7, 1.5],
            None,
            &ctx(),
        )
        .expect_err("probability zero");
        match error {
            LinearConditioningError::ImpossibleEvidence { functionals, dependent_on, .. } => {
                assert!(!functionals.is_empty());
                assert!(functionals.iter().all(|f| f == "a" || f == "b"));
                assert!(!dependent_on.is_empty());
            }
            other => panic!("expected an impossible-evidence refusal, got {other:?}"),
        }
    }

    // Catches a wrong pseudo-determinant: S = [[1, 2], [2, 4]] has the single non-zero
    // eigenvalue 5 and y = (1, 2) lies on its range with y'S^+y = (1 + 4)^2 / 5 / 5 = 1, so
    // the log density is -0.5 (ln 2 pi + ln 5 + 1).
    #[test]
    fn rank_deficient_evidence_density_uses_the_pseudo_determinant() {
        let pair = functionals(2, &[("a", &[(0, 1.0)]), ("b", &[(0, 2.0)])]);
        let result = condition_gaussian_linear(
            &[0.0, 0.0],
            &[1.0, 0.0, 0.0, 1.0],
            &digest(),
            &pair,
            &[1.0, 2.0],
            None,
            &ctx(),
        )
        .expect("conditions");
        close(result.log_evidence_density(), -0.5 * (ln_two_pi() + 5.0_f64.ln() + 1.0), 1e-13);
    }

    // Catches an identity that ignores part of the evidence.
    #[test]
    fn the_identity_covers_the_base_law_the_functionals_and_the_evidence_bits() {
        let reference = condition_unit_pair(2.0, None).expect("conditions");
        let other_value = condition_unit_pair(2.5, None).expect("conditions");
        let with_noise = condition_unit_pair(2.0, Some(&[0.0])).expect("conditions");
        let again = condition_unit_pair(2.0, None).expect("conditions");
        assert_eq!(reference.identity(), again.identity());
        assert_ne!(reference.identity(), other_value.identity());
        assert_ne!(reference.identity(), with_noise.identity());
        let sum = functionals(2, &[("sum", &[(0, 1.0), (1, 1.0)])]);
        let other_base = condition_gaussian_linear(
            &[0.0, 0.0],
            &[1.0, 0.0, 0.0, 1.0],
            &SemanticDigest::from_bytes([8; 32]),
            &sum,
            &[2.0],
            None,
            &ctx(),
        )
        .expect("conditions");
        assert_ne!(reference.identity(), other_base.identity());
    }

    // Catches a functional set built from an unobservable window.
    #[test]
    fn an_incomplete_operator_row_is_refused_as_a_functional() {
        let operator = AggregateOperator::from_windows(
            "q",
            RowKind::Flow,
            WindowSpec::new(3, 3, 0).expect("window"),
            4,
            EdgePolicy::AllowIncompleteTrailing,
        )
        .expect("operator");
        let error = LinearFunctionals::from_operator(&operator).expect_err("incomplete");
        assert!(error.to_string().contains("q[1]"));
    }

    // Catches a cancelled run that still allocates and computes.
    #[test]
    fn a_cancelled_context_is_refused_before_any_work() {
        let context = ctx();
        context.cancellation.cancel();
        let sum = functionals(2, &[("sum", &[(0, 1.0), (1, 1.0)])]);
        let error = condition_gaussian_linear(
            &[0.0, 0.0],
            &[1.0, 0.0, 0.0, 1.0],
            &digest(),
            &sum,
            &[1.0],
            None,
            &context,
        )
        .expect_err("cancelled");
        assert_eq!(error, LinearConditioningError::Admission(AdmissionRefusal::Cancelled));
    }

    fn lattice() -> Vec<f64> {
        // x1 and x2 each in {0, 1, 2, 3}, all 16 pairs.
        (0..4).flat_map(|a| (0..4).flat_map(move |b| [f64::from(a), f64::from(b)])).collect()
    }

    // Catches wrong accept sets or weights. Pairs with 2 <= x1 + x2 <= 4: sum 2 has 3,
    // sum 3 has 4, sum 4 has 3, so 10 draws, ESS 10 for 0/1 weights and probability 10/16.
    // E[x1] = (0+1+2 + 0+1+2+3 + 1+2+3) / 10 = 15/10 and sum x1^2 = 5 + 14 + 14 = 33, so the
    // squared deviations sum to 33 - 10 * 1.5^2 = 10.5 and the standard error is
    // sqrt(10.5) / 10.
    #[test]
    fn interval_evidence_on_a_lattice_matches_the_hand_count() {
        let data = lattice();
        let law = DrawLaw::new(&data, 16, 2, DrawPairing::Joint).expect("law");
        let sum = functionals(2, &[("sum", &[(0, 1.0), (1, 1.0)])]);
        let x1 = functionals(2, &[("x1", &[(0, 1.0)])]);
        let result =
            condition_draws_on_intervals(&law, &sum, &[(2.0, 4.0)], &x1, &ctx()).expect("weights");
        close(result.effective_sample_size(), 10.0, 1e-12);
        close(result.means()[0], 1.5, 1e-13);
        close(result.variances()[0], 1.05, 1e-13);
        close(result.standard_errors()[0], 10.5_f64.sqrt() / 10.0, 1e-13);
        close(result.weights().iter().sum::<f64>(), 1.0, 1e-13);
        match result.evidence() {
            EvidenceEstimate::Probability { estimate, .. } => close(estimate, 10.0 / 16.0, 1e-15),
            other => panic!("expected a probability, got {other:?}"),
        }
    }

    // Catches a zero-acceptance run that returns NaN: no pair sums to 10.
    #[test]
    fn interval_evidence_no_draw_satisfies_is_refused_with_the_probability_bound() {
        let data = lattice();
        let law = DrawLaw::new(&data, 16, 2, DrawPairing::Joint).expect("law");
        let sum = functionals(2, &[("sum", &[(0, 1.0), (1, 1.0)])]);
        let x1 = functionals(2, &[("x1", &[(0, 1.0)])]);
        let error = condition_draws_on_intervals(&law, &sum, &[(10.0, 11.0)], &x1, &ctx())
            .expect_err("nothing accepted");
        assert_eq!(
            error,
            LinearConditioningError::NoAcceptedDraws { n_draws: 16, probability_bound: 1.0 / 16.0 }
        );
    }

    // Catches wrong likelihood weights: draws x in {0, 1, 2}, y = 1, R = 1 give log weights
    // (-1/2, 0, -1/2), so w = (a, 1, a) with a = exp(-1/2): the weighted mean is 1 by
    // symmetry, ESS = (1 + 2a)^2 / (1 + 2 a^2), and the log marginal likelihood is
    // -ln(2 pi)/2 + ln((1 + 2a) / 3).
    #[test]
    fn likelihood_weights_on_a_hand_lattice() {
        let data = [0.0, 1.0, 2.0];
        let law = DrawLaw::new(&data, 3, 1, DrawPairing::Joint).expect("law");
        let x = functionals(1, &[("x", &[(0, 1.0)])]);
        let result =
            condition_draws_on_values(&law, &x, &[1.0], &[1.0], &x, &ctx()).expect("weights");
        let a = (-0.5_f64).exp();
        close(result.means()[0], 1.0, 1e-14);
        close(result.effective_sample_size(), (1.0 + 2.0 * a).powi(2) / (1.0 + 2.0 * a * a), 1e-13);
        close(result.weights()[0], a / (1.0 + 2.0 * a), 1e-14);
        match result.evidence() {
            EvidenceEstimate::LogMarginalLikelihood { estimate } => {
                close(estimate, -0.5 * ln_two_pi() + ((1.0 + 2.0 * a) / 3.0).ln(), 1e-13);
            }
            other => panic!("expected a log marginal likelihood, got {other:?}"),
        }
    }

    // Catches exact value evidence slipping through as a likelihood.
    #[test]
    fn zero_noise_value_evidence_on_draws_is_refused() {
        let data = [0.0, 1.0, 2.0];
        let law = DrawLaw::new(&data, 3, 1, DrawPairing::Joint).expect("law");
        let x = functionals(1, &[("x", &[(0, 1.0)])]);
        let error = condition_draws_on_values(&law, &x, &[1.0], &[0.0], &x, &ctx())
            .expect_err("measure zero");
        assert!(matches!(error, LinearConditioningError::ZeroNoiseLikelihood { .. }));
    }

    // Catches an unlabelled or inexact linear update. The draws are constructed to be exactly
    // Gaussian-linear in-sample: a = (-1, 1, -1, 1) and d = (1, 1, -1, -1) have zero sample
    // covariance, and b = a / 2 + d. Then Var(a) = 4/3, Cov(b, a) = 2/3 so the regression
    // slope is exactly 1/2, and the update to a = 2 maps every draw to a' = 2 and
    // b' = b + (2 - a) / 2 = d + 1 = (2, 2, 0, 0): mean 1 = 0 + 2 / 2 and variance
    // Var(d) = 4/3 (= Var(b) - slope^2 Var(a) = 5/3 - 1/3). With N = 4 there are 2 batches
    // of 2 draws with means 2 and 0, so the standard error is sqrt(2) / sqrt(2) = 1.
    #[test]
    fn the_linear_update_is_exact_on_in_sample_gaussian_linear_draws_and_is_labelled() {
        let a = [-1.0, 1.0, -1.0, 1.0];
        let d = [1.0, 1.0, -1.0, -1.0];
        let data: Vec<f64> = (0..4).flat_map(|i| [a[i], 0.5 * a[i] + d[i]]).collect();
        let law = DrawLaw::new(&data, 4, 2, DrawPairing::Joint).expect("law");
        let on_a = functionals(2, &[("a", &[(0, 1.0)])]);
        let b = functionals(2, &[("b", &[(1, 1.0)])]);
        let update =
            gaussian_linear_update(&law, &on_a, &[2.0], None, None, &b, &ctx()).expect("update");
        assert_eq!(update.label(), UpdateLabel::GaussianLinearApproximation);
        assert_eq!(update.rank(), 1);
        for i in 0..4 {
            close(update.draws()[i * 2], 2.0, 1e-13);
            close(update.draws()[i * 2 + 1], d[i] + 1.0, 1e-13);
        }
        close(update.means()[0], 1.0, 1e-13);
        assert_eq!(update.n_batches(), 2);
        close(update.standard_errors()[0], 1.0, 1e-13);
    }

    // Catches a noisy update without perturbations.
    #[test]
    fn a_noisy_linear_update_needs_its_perturbation_draws() {
        let data = [0.0, 1.0, 2.0, 3.0];
        let law = DrawLaw::new(&data, 4, 1, DrawPairing::Joint).expect("law");
        let x = functionals(1, &[("x", &[(0, 1.0)])]);
        let error = gaussian_linear_update(&law, &x, &[1.0], Some(&[0.5]), None, &x, &ctx())
            .expect_err("perturbations missing");
        assert!(matches!(error, LinearConditioningError::Shape(_)));
    }

    // Catches pairing across independent marginals.
    #[test]
    fn independent_marginal_draws_are_refused() {
        let data = [0.0, 1.0, 2.0, 3.0];
        let error = DrawLaw::new(&data, 2, 2, DrawPairing::IndependentMarginals)
            .expect_err("not a joint law");
        assert_eq!(error, DrawLawError::IndependentMarginals);
    }
}
