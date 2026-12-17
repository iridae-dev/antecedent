//! Conditioning a continuous joint law on declared linear functionals.
//!
//! A functional is a row of an [`AggregateOperator`], so a sum, a mean or an end-of-window
//! value over a declared window is the same object here as in every other consumer of the
//! operator; a set of functionals is the operator itself. Laws are the stats crate's:
//! [`ResultLaw`] for a Gaussian law and [`DrawsLaw`] for retained draws. Evidence on
//! functionals reaches a law in three ways.
//!
//! * [`condition_gaussian_linear`]: exact conditioning of a Gaussian law on `y = A x + e`,
//!   `e ~ N(0, R)` with `R` diagonal and possibly zero. A redundant but consistent set of
//!   functionals is accepted through the range of `S = A Sigma A' + R`; an inconsistent set
//!   is a typed refusal naming the functionals that cannot be reproduced from the others. The
//!   result is a Gaussian law on the base law's normality basis (the conditional of a normal
//!   law is normal on the same ground), whose declaration records the base law's identity and
//!   the evidence.
//! * [`condition_draws_on_intervals`] and [`condition_draws_on_values`]: self-normalised
//!   importance weighting of jointly aligned draws, with the effective sample size and the
//!   Monte Carlo standard error of every requested summary. The draws are not resampled: the
//!   result is the same draws carrying the weights, under an alignment key derived from the
//!   input key and the evidence, because a reweighted set is not the rows of the original.
//!   Input weights are multiplied in.
//! * [`gaussian_linear_update`]: the linear update of the draws for exact value evidence,
//!   which has probability zero on a continuous law. The result is a draw set (it declares a
//!   sample, linear maps and marginals and nothing else, never a Gaussian law), under the
//!   label [`UpdateLabel::GaussianLinearApproximation`]; the bias a non-Gaussian law adds to
//!   it is not estimated. Each updated draw depends on the sample covariance of all draws, so
//!   the alignment key is derived as for a reweighting.
//!
//! A draw set whose alignment key is [`AlignmentKey::Unaligned`] pairs its rows with nothing
//! and is refused by every kernel here: a functional of several coordinates has a value only
//! on a declared joint realisation.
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

use antecedent_core::ExecutionContext;
use antecedent_core::execution::{AdmissionError, AdmissionLease};
use antecedent_core::identity::{CanonicalWriter, SemanticDigest};
use antecedent_stats::result_law::{
    AlignmentKey, DrawsLaw, GaussianLaw, LawDeclaration, LawForm, ResultLaw, ResultLawError,
};

use crate::aggregate::AggregateOperator;
use crate::error::ModelError;

const TAG_CONDITIONED: &str = "antecedent.model.compose.gaussian_linear_conditioned.v1";
const TAG_INTERVAL_STEP: &str = "antecedent.model.compose.draws_on_intervals.v1";
const TAG_VALUE_STEP: &str = "antecedent.model.compose.draws_on_values.v1";
const TAG_UPDATE_STEP: &str = "antecedent.model.compose.gaussian_linear_update.v1";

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
    /// The draw set's alignment key is [`AlignmentKey::Unaligned`]: its rows pair with
    /// nothing, so a row is not a declared joint realization and a functional of several
    /// coordinates has no value on it.
    #[error("the draws are not jointly aligned realizations: their alignment key is unaligned")]
    NotAligned,
}

/// Refuse a draw set that pairs its rows with nothing.
pub(crate) fn require_joint(draws: &DrawsLaw) -> Result<(), DrawLawError> {
    if matches!(draws.alignment(), AlignmentKey::Unaligned) {
        Err(DrawLawError::NotAligned)
    } else {
        Ok(())
    }
}

/// Row `i` of a draw set: one joint realization of every coordinate.
///
/// # Panics
/// When `i >= draws.len()`.
pub(crate) fn draw_row(draws: &DrawsLaw, i: usize) -> &[f64] {
    let width = draws.dimension();
    &draws.values()[i * width..(i + 1) * width]
}

/// The model-layer refusal for a refusal of a stats-crate law operation.
#[allow(clippy::needless_pass_by_value, reason = "map_err passes the law refusal by value")]
pub(crate) fn law_error(error: ResultLawError) -> ModelError {
    match &error {
        ResultLawError::Cancelled => ModelError::Cancelled,
        ResultLawError::UndeclaredOperation { form, operation } => {
            ModelError::OperationNotDeclared {
                mechanism: form.name().to_owned(),
                operation: operation.name().to_owned(),
            }
        }
        ResultLawError::Invalid { .. } | ResultLawError::Shape { .. } => {
            ModelError::Shape { message: error.to_string() }
        }
        _ => ModelError::Numerical { message: error.to_string() },
    }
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
    /// A refusal of the stats crate's law construction or operation.
    #[error(transparent)]
    Law(#[from] ResultLawError),
    /// Exact conditioning is declared for Gaussian laws only; no other form is conditioned by
    /// treating it as one.
    #[error("exact linear conditioning needs a Gaussian law, not a {form} law")]
    NotGaussian {
        /// The form of the law supplied.
        form: LawForm,
    },
    /// The draws carry weights and the kernel is defined for equally weighted draws. They are
    /// refused, not resampled.
    #[error("the draws carry weights, which this kernel does not use; it never resamples them")]
    WeightedDraws,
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

// -------------------------------------------------------------- functionals

/// Refuse a set of functionals that is empty or holds an unobservable window, and one that
/// reads another number of coordinates than the law has.
fn check_functionals(
    functionals: &AggregateOperator,
    coordinates: usize,
) -> Result<(), LinearConditioningError> {
    if functionals.n_rows() == 0 {
        return Err(LinearConditioningError::Shape("no functionals declared".into()));
    }
    if let Some(name) = functionals.first_incomplete() {
        return Err(LinearConditioningError::Shape(format!(
            "functional `{name}` is an incomplete window and is not observable"
        )));
    }
    if functionals.n_inputs() != coordinates {
        return Err(LinearConditioningError::Shape(format!(
            "functionals read {} coordinates but the law has {coordinates}",
            functionals.n_inputs()
        )));
    }
    Ok(())
}

/// Refuse draws that are weighted when the kernel is defined for equally weighted draws.
fn require_unweighted(draws: &DrawsLaw) -> Result<(), LinearConditioningError> {
    if draws.weights().is_some() { Err(LinearConditioningError::WeightedDraws) } else { Ok(()) }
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

/// The Gaussian law after conditioning on linear functionals, with the declaration that names
/// it.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearConditioned {
    law: GaussianLaw,
    declaration: LawDeclaration,
    law_identity: SemanticDigest,
    rank: usize,
    pivots: Vec<usize>,
    log_evidence_density: f64,
    rank_tolerance: f64,
}

impl LinearConditioned {
    /// The posterior as a result law: Gaussian, on the base law's normality basis, so its CDF,
    /// quantile and density of every linear functional are declared exactly as the base law's
    /// were.
    #[must_use]
    pub fn law(&self) -> ResultLaw {
        ResultLaw::Gaussian(self.law.clone())
    }

    /// The posterior as a Gaussian law, consumed.
    #[must_use]
    pub fn into_law(self) -> ResultLaw {
        ResultLaw::Gaussian(self.law)
    }

    /// Posterior mean over the law's coordinates.
    #[must_use]
    pub fn mean(&self) -> &[f64] {
        self.law.mean()
    }

    /// Row-major posterior covariance, symmetrised.
    #[must_use]
    pub fn covariance(&self) -> &[f64] {
        self.law.covariance()
    }

    /// The declaration of the posterior: the base declaration with its declaration digest
    /// replaced by one that records the base law's identity and the evidence.
    #[must_use]
    pub const fn declaration(&self) -> &LawDeclaration {
        &self.declaration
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

    /// The identity of the posterior law: its form, basis and coordinate count under its
    /// declaration. It differs from the base law's identity and changes with the functionals,
    /// the values and the noise variances.
    #[must_use]
    pub const fn law_identity(&self) -> SemanticDigest {
        self.law_identity
    }
}

/// Condition the Gaussian law `base` on `y = A x + e`, `e ~ N(0, diag(noise_variance))`.
///
/// `declaration` is the base law's declaration; the identity of the base law is computed from
/// it and enters the posterior's declaration together with the functionals, the values and the
/// noise variances. `values` holds one value per functional in declaration order;
/// `noise_variance` is `None` for exact values, otherwise one non-negative variance per
/// functional. The posterior keeps the base law's normality basis.
///
/// # Errors
/// [`LinearConditioningError::NotGaussian`] for any other form; shape, finiteness and
/// symmetry refusals; [`LinearConditioningError::InvalidNoise`];
/// [`LinearConditioningError::ImpossibleEvidence`] when the values are not reproducible from
/// the independent functionals; [`LinearConditioningError::Admission`] when the work or
/// bytes are not admitted or the context is cancelled.
#[allow(clippy::too_many_lines, reason = "the conditioning steps read in order in one place")]
pub fn condition_gaussian_linear(
    base: &ResultLaw,
    declaration: &LawDeclaration,
    functionals: &AggregateOperator,
    values: &[f64],
    noise_variance: Option<&[f64]>,
    ctx: &ExecutionContext,
) -> Result<LinearConditioned, LinearConditioningError> {
    let ResultLaw::Gaussian(gaussian) = base else {
        return Err(LinearConditioningError::NotGaussian { form: base.form() });
    };
    let (mean, covariance) = (gaussian.mean(), gaussian.covariance());
    let n = mean.len();
    let k = functionals.n_rows();
    check_functionals(functionals, n)?;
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
                    functional: functionals.names()[i].clone(),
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
        for (coordinate, weight) in functionals.row(j) {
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
                .map(|(coordinate, weight)| weight * a_sigma[i * n + coordinate])
                .sum();
        }
        let row: Vec<(usize, f64)> = functionals.row(i).collect();
        let mut magnitude = 0.0;
        for &(a, wa) in &row {
            for &(b, wb) in &row {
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
    functionals.apply(mean, &mut a_mu)?;
    let residual: Vec<f64> = values.iter().zip(&a_mu).map(|(y, m)| y - m).collect();
    let residual_scale: Vec<f64> = (0..k)
        .map(|i| {
            values[i].abs()
                + functionals
                    .row(i)
                    .map(|(coordinate, weight)| weight.abs() * mean[coordinate].abs())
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

    let posterior = GaussianLaw::new(posterior_mean, &posterior_covariance, gaussian.basis())?;
    let base_identity = base.law_identity(declaration);
    let mut w = CanonicalWriter::new(TAG_CONDITIONED);
    w.bytes(functionals.identity().as_bytes()).reals(values);
    match noise_variance {
        Some(noise) => w.presence(true).reals(noise),
        None => w.presence(false),
    };
    let lineage = SemanticDigest::from_bytes(w.finish());
    let declaration = LawDeclaration::derived((declaration, &base_identity), &[], &lineage, &[]);
    let law_identity = ResultLaw::Gaussian(posterior.clone()).law_identity(&declaration);
    Ok(LinearConditioned {
        law: posterior,
        declaration,
        law_identity,
        rank,
        pivots: factor.pivots().to_vec(),
        log_evidence_density,
        rank_tolerance: tolerance,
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

/// The draws carrying their importance weights, and self-normalised summaries of the targets
/// under them.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedDraws {
    law: DrawsLaw,
    effective_sample_size: f64,
    target_names: Vec<String>,
    means: Vec<f64>,
    variances: Vec<f64>,
    standard_errors: Vec<f64>,
    evidence: EvidenceEstimate,
}

impl WeightedDraws {
    /// The same draws, unresampled, carrying the normalised weights (input weights times the
    /// evidence weights) under an alignment key derived from the input key and the evidence.
    /// A set aligned with the input draws is therefore not taken for aligned with these.
    #[must_use]
    pub const fn law(&self) -> &DrawsLaw {
        &self.law
    }

    /// The weighted draws, consumed.
    #[must_use]
    pub fn into_law(self) -> DrawsLaw {
        self.law
    }

    /// Normalised weight of every draw; they sum to one.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        self.law.weights().unwrap_or(&[])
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

/// Summarise `targets` under the unnormalised `weights` (one per draw, input weights already
/// folded in) and return the draws carrying the normalised weights under the key derived from
/// the input key and `step`, the digest of the evidence.
fn summarise(
    law: &DrawsLaw,
    weights: &[f64],
    targets: &AggregateOperator,
    evidence: EvidenceEstimate,
    step: &SemanticDigest,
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
        targets.apply(draw_row(law, i), &mut values)?;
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
        targets.apply(draw_row(law, i), &mut values)?;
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
    let normalised: Vec<f64> = weights.iter().map(|w| w / total).collect();
    let weighted = DrawsLaw::new(
        law.values().to_vec(),
        law.dimension(),
        Some(normalised),
        law.alignment().derived(step),
    )?;
    Ok(WeightedDraws {
        law: weighted,
        effective_sample_size: total * total / squares,
        target_names: targets.names().to_vec(),
        means,
        variances,
        standard_errors,
        evidence,
    })
}

/// Check the draws and the functionals and admit the kernel's work and bytes.
fn draw_admission(
    law: &DrawsLaw,
    evidence: &AggregateOperator,
    targets: &AggregateOperator,
    ctx: &ExecutionContext,
) -> Result<AdmissionLease, LinearConditioningError> {
    require_joint(law)?;
    check_functionals(evidence, law.dimension())?;
    check_functionals(targets, law.dimension())?;
    let per_draw = (evidence.nnz() as u128).saturating_add(targets.nnz() as u128).max(1);
    let n_draws = law.len() as u128;
    let work = n_draws.saturating_mul(per_draw).saturating_mul(3);
    let cells = n_draws
        .saturating_mul(2)
        .saturating_add(n_draws.saturating_mul(law.dimension() as u128 + 1))
        .saturating_add((evidence.n_rows() + 3 * targets.n_rows()) as u128);
    Ok(admit_kernel(ctx, work, cells)?)
}

/// The digest of an evidence declaration: the functionals and the evidence bits.
fn evidence_step(
    tag: &str,
    evidence: &AggregateOperator,
    bounds_or_values: &[f64],
    noise: &[f64],
) -> SemanticDigest {
    let mut w = CanonicalWriter::new(tag);
    w.bytes(evidence.identity().as_bytes()).reals(bounds_or_values).reals(noise);
    SemanticDigest::from_bytes(w.finish())
}

/// The input weight of every draw: the weights it carries, or one each.
fn input_weights(law: &DrawsLaw) -> Vec<f64> {
    law.weights().map_or_else(|| vec![1.0; law.len()], <[f64]>::to_vec)
}

/// Condition draws on interval evidence `lower_j <= (A x)_j <= upper_j` for every evidence
/// functional `j` (a bound may be infinite), by 0/1 importance weights multiplied into the
/// weights the draws already carry, and summarise the `targets` under the accepted draws. The
/// draws are returned with the weights, not resampled.
///
/// # Errors
/// [`DrawLawError::NotAligned`] for unaligned draws;
/// [`LinearConditioningError::NoAcceptedDraws`] when no draw of positive weight satisfies the
/// evidence, with the evidence probability bound `1 / ESS` of the input draws (`1 / N`
/// unweighted); shape refusals; admission refusals.
pub fn condition_draws_on_intervals(
    law: &DrawsLaw,
    evidence: &AggregateOperator,
    bounds: &[(f64, f64)],
    targets: &AggregateOperator,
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
                evidence.names()[i]
            )));
        }
    }
    let input = input_weights(law);
    let total_input: f64 = input.iter().sum();
    let mut observed = vec![0.0_f64; evidence.n_rows()];
    let mut weights = vec![0.0_f64; law.len()];
    let mut accepted_mass = 0.0_f64;
    for (i, slot) in weights.iter_mut().enumerate() {
        poll(ctx)?;
        evidence.apply(draw_row(law, i), &mut observed)?;
        if observed.iter().zip(bounds).all(|(&v, &(lo, hi))| v >= lo && v <= hi) {
            *slot = input[i];
            accepted_mass += input[i];
        }
    }
    let effective = law.kish_effective_sample_size();
    if accepted_mass <= 0.0 {
        return Err(LinearConditioningError::NoAcceptedDraws {
            n_draws: law.len(),
            probability_bound: 1.0 / effective,
        });
    }
    let p = accepted_mass / total_input;
    let evidence_estimate = EvidenceEstimate::Probability {
        estimate: p,
        standard_error: (p * (1.0 - p) / effective).sqrt(),
    };
    let flat_bounds: Vec<f64> = bounds.iter().flat_map(|&(lo, hi)| [lo, hi]).collect();
    let step = evidence_step(TAG_INTERVAL_STEP, evidence, &flat_bounds, &[]);
    summarise(law, &weights, targets, evidence_estimate, &step, ctx)
}

/// Condition draws on value evidence `y = A x + e`, `e ~ N(0, diag(noise_variance))` with
/// every variance positive, by likelihood weights `exp(-(y - A x_i)^2 / 2R)` evaluated in
/// log space and multiplied into the weights the draws already carry, and summarise the
/// `targets`. The draws are returned with the weights, not resampled.
///
/// # Errors
/// [`DrawLawError::NotAligned`] for unaligned draws;
/// [`LinearConditioningError::ZeroNoiseLikelihood`] for a zero noise variance;
/// [`LinearConditioningError::InvalidNoise`]; shape and admission refusals.
pub fn condition_draws_on_values(
    law: &DrawsLaw,
    evidence: &AggregateOperator,
    values: &[f64],
    noise_variance: &[f64],
    targets: &AggregateOperator,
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
                functional: evidence.names()[i].clone(),
                variance,
            });
        }
        if variance.abs() <= 0.0 {
            return Err(LinearConditioningError::ZeroNoiseLikelihood {
                functional: evidence.names()[i].clone(),
            });
        }
    }
    let input = input_weights(law);
    let total_input: f64 = input.iter().sum();
    let mut observed = vec![0.0_f64; k];
    let mut log_weights = vec![0.0_f64; law.len()];
    for (i, slot) in log_weights.iter_mut().enumerate() {
        poll(ctx)?;
        evidence.apply(draw_row(law, i), &mut observed)?;
        *slot = -observed
            .iter()
            .zip(values)
            .zip(noise_variance)
            .map(|((o, y), r)| (y - o) * (y - o) / (2.0 * r))
            .sum::<f64>();
    }
    // The largest log likelihood among draws that carry weight, so a zero-weight draw cannot
    // set the scale and underflow the rest.
    let top = log_weights
        .iter()
        .zip(&input)
        .filter(|(_, weight)| **weight > 0.0)
        .map(|(lw, _)| *lw)
        .fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> =
        log_weights.iter().zip(&input).map(|(lw, w)| w * (lw - top).exp()).collect();
    let total: f64 = weights.iter().sum();
    let constant: f64 = -0.5 * noise_variance.iter().map(|r| ln_two_pi() + r.ln()).sum::<f64>();
    let estimate = constant + top + total.ln() - total_input.ln();
    let step = evidence_step(TAG_VALUE_STEP, evidence, values, noise_variance);
    summarise(
        law,
        &weights,
        targets,
        EvidenceEstimate::LogMarginalLikelihood { estimate },
        &step,
        ctx,
    )
}

// ------------------------------------------------------------ linear update

/// What a linearly updated draw set is, so that it is never read as an exact conditional.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum UpdateLabel {
    /// Draws moved by the Gaussian-linear update built from their own sample covariance. The
    /// moved draws are an approximation to the conditional law, and the bias a non-Gaussian
    /// law adds is not estimated. The result is a draw set: it declares a sample, linear maps
    /// and marginals, and never a CDF, quantile or density, whatever the input law was.
    GaussianLinearApproximation,
}

/// Draws after the Gaussian-linear update, with the batch-means error of the target means.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearUpdate {
    label: UpdateLabel,
    law: DrawsLaw,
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

    /// The updated draws as a draw set, `n_draws x n_coords` row-major. Its alignment key is
    /// derived from the input key and the evidence: each updated draw depends on the sample
    /// covariance of every input draw, so the rows are not the input rows transformed one by
    /// one. It is labelled by [`Self::label`] wherever it is published, and it is a
    /// [`ResultLaw::Draws`] only; it declares no Gaussian operation.
    #[must_use]
    pub const fn law(&self) -> &DrawsLaw {
        &self.law
    }

    /// The updated draws, consumed.
    #[must_use]
    pub fn into_law(self) -> DrawsLaw {
        self.law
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
/// The result is a draw set labelled [`UpdateLabel::GaussianLinearApproximation`]; it is never
/// returned as a Gaussian law, because the input is retained draws and nothing says they are
/// normal. The bias a non-Gaussian law adds is not estimated here. The sample covariance is
/// unweighted, so draws that carry weights are refused rather than resampled.
///
/// # Errors
/// [`DrawLawError::NotAligned`] for unaligned draws;
/// [`LinearConditioningError::WeightedDraws`]; shape and admission refusals;
/// [`LinearConditioningError::InvalidNoise`]; [`LinearConditioningError::ImpossibleEvidence`]
/// for values outside the range of the sample covariance; fewer than two draws.
#[allow(clippy::too_many_lines, reason = "the draw update reads in order in one place")]
pub fn gaussian_linear_update(
    law: &DrawsLaw,
    evidence: &AggregateOperator,
    values: &[f64],
    noise_variance: Option<&[f64]>,
    perturbations: Option<&[f64]>,
    targets: &AggregateOperator,
    ctx: &ExecutionContext,
) -> Result<LinearUpdate, LinearConditioningError> {
    let (big_n, n, k) = (law.len(), law.dimension(), evidence.n_rows());
    require_joint(law)?;
    require_unweighted(law)?;
    check_functionals(evidence, n)?;
    check_functionals(targets, n)?;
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
                    functional: evidence.names()[i].clone(),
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
        evidence.apply(draw_row(law, i), &mut observed[i * k..(i + 1) * k])?;
        for (slot, &value) in mean_x.iter_mut().zip(draw_row(law, i)) {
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
        let x = draw_row(law, i);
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
                    .map(|(coordinate, weight)| weight.abs() * mean_x[coordinate].abs())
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
        for (c, &x) in draw_row(law, i).iter().enumerate() {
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
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "sqrt(N) floored is a non-negative batch count no larger than N"
    )]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "sqrt(N) floored is a non-negative batch count no larger than N"
    )]
    let n_batches = ((big_n as f64).sqrt().floor() as usize).clamp(2, big_n);
    let mut counts = vec![0usize; n_batches];
    let mut sums = vec![0.0_f64; n_batches * t];
    let mut values_t = vec![0.0_f64; t];
    for i in 0..big_n {
        poll(ctx)?;
        let batch = i * n_batches / big_n;
        counts[batch] += 1;
        targets.apply(&updated[i * n..(i + 1) * n], &mut values_t)?;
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
    let mut step = CanonicalWriter::new(TAG_UPDATE_STEP);
    step.bytes(evidence.identity().as_bytes()).reals(values);
    match noise_variance {
        Some(noise) => step.presence(true).reals(noise),
        None => step.presence(false),
    };
    match perturbations.filter(|_| noisy) {
        Some(draws) => step.presence(true).reals(draws),
        None => step.presence(false),
    };
    let alignment = law.alignment().derived(&SemanticDigest::from_bytes(step.finish()));
    Ok(LinearUpdate {
        label: UpdateLabel::GaussianLinearApproximation,
        law: DrawsLaw::new(updated, n, None, alignment)?,
        rank,
        target_names: targets.names().to_vec(),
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
    use antecedent_stats::result_law::{
        Basis, ColumnCoordinate, Coordinates, LawEvidence, LawParts, MomentsLaw, NormalityBasis,
        Operation, ProviderSource, QuantityCoordinates, Reading, Regime, Subject, jointly_usable,
    };

    use super::*;
    use crate::aggregate::{EdgePolicy, RowKind, RowSpec, WindowSpec};

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(1)
    }

    fn functionals(n: usize, rows: &[(&str, &[(usize, f64)])]) -> AggregateOperator {
        AggregateOperator::from_rows(
            n,
            rows.iter()
                .map(|(name, terms)| RowSpec::new(*name, RowKind::Weighted, terms.to_vec()))
                .collect(),
        )
        .expect("valid functionals")
    }

    fn digest() -> SemanticDigest {
        SemanticDigest::from_bytes([7; 32])
    }

    fn declaration(seed: u8) -> LawDeclaration {
        let d = |b: u8| SemanticDigest::from_bytes([b; 32]);
        let quantity = QuantityCoordinates {
            population: d(1),
            regime: Regime::observed().labelled(d(2)),
            horizon: d(3),
            functional: d(4),
            units: d(5),
        };
        LawDeclaration::new(LawParts {
            declaration: d(seed),
            coordinates: Coordinates::uniform(ColumnCoordinate::new(quantity)),
            provider: d(6),
            source: ProviderSource::Native { mechanism_version: d(7) },
            reading: Reading::Observational,
            subject: Subject::Outcome,
            basis: Basis::Predictive,
            evidence: LawEvidence::declared(vec![d(9)]),
        })
        .expect("an observational declaration")
    }

    fn gaussian(mean: &[f64], covariance: &[f64], basis: NormalityBasis) -> ResultLaw {
        ResultLaw::Gaussian(GaussianLaw::new(mean.to_vec(), covariance, basis).expect("gaussian"))
    }

    fn unit_pair() -> ResultLaw {
        gaussian(&[0.0, 0.0], &[1.0, 0.0, 0.0, 1.0], NormalityBasis::DeclaredModelLaw)
    }

    fn aligned(data: Vec<f64>, coordinates: usize) -> DrawsLaw {
        DrawsLaw::new(data, coordinates, None, AlignmentKey::DeclaredBlock(digest()))
            .expect("draws")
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
        condition_gaussian_linear(&unit_pair(), &declaration(1), &sum, &[sum_value], noise, &ctx())
    }

    // X=(X0,X1) has independent variances 1 and 4. Observing X0+X1=5
    // gives mean (1,4) and covariance [[.8,-.8],[-.8,.8]].
    #[test]
    fn asymmetric_coordinate_weights_survive_gaussian_conditioning() {
        let law = gaussian(&[0.0, 0.0], &[1.0, 0.0, 0.0, 4.0], NormalityBasis::DeclaredModelLaw);
        let sum = functionals(2, &[("sum", &[(0, 1.0), (1, 1.0)])]);
        let result = condition_gaussian_linear(&law, &declaration(1), &sum, &[5.0], None, &ctx())
            .expect("conditions");
        assert_eq!(result.mean().len(), 2);
        assert_eq!(result.covariance().len(), 4);
        for (actual, expected) in result.mean().iter().zip([1.0, 4.0]) {
            close(*actual, expected, 1e-12);
        }
        for (actual, expected) in result.covariance().iter().zip([0.8, -0.8, -0.8, 0.8]) {
            close(*actual, expected, 1e-12);
        }
        close(result.log_evidence_density(), normal_log_density(5.0, 0.0, 5.0), 1e-12);
        assert!(condition_gaussian_linear(&law, &declaration(1), &sum, &[], None, &ctx()).is_err());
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
        let base = gaussian(law.mean(), law.covariance_matrix(), NormalityBasis::DeclaredModelLaw);
        let mine = condition_gaussian_linear(&base, &declaration(1), &y, &[1.0], None, &ctx())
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
        let base = unit_pair();
        let both =
            condition_gaussian_linear(&base, &declaration(1), &pair, &[0.7, 1.4], None, &ctx())
                .expect("redundant but consistent");
        let one = condition_gaussian_linear(&base, &declaration(1), &single, &[0.7], None, &ctx())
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
            &unit_pair(),
            &declaration(1),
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
            &unit_pair(),
            &declaration(1),
            &pair,
            &[1.0, 2.0],
            None,
            &ctx(),
        )
        .expect("conditions");
        close(result.log_evidence_density(), -0.5 * (ln_two_pi() + 5.0_f64.ln() + 1.0), 1e-13);
    }

    // Catches a law identity that ignores part of the evidence or the base declaration.
    #[test]
    fn the_law_identity_covers_the_base_declaration_the_functionals_and_the_evidence_bits() {
        let reference = condition_unit_pair(2.0, None).expect("conditions");
        let other_value = condition_unit_pair(2.5, None).expect("conditions");
        let with_noise = condition_unit_pair(2.0, Some(&[0.0])).expect("conditions");
        let again = condition_unit_pair(2.0, None).expect("conditions");
        assert_eq!(reference.law_identity(), again.law_identity());
        assert_ne!(reference.law_identity(), other_value.law_identity());
        assert_ne!(reference.law_identity(), with_noise.law_identity());
        let sum = functionals(2, &[("sum", &[(0, 1.0), (1, 1.0)])]);
        let other_base =
            condition_gaussian_linear(&unit_pair(), &declaration(2), &sum, &[2.0], None, &ctx())
                .expect("conditions");
        assert_ne!(reference.law_identity(), other_base.law_identity());
        let other_functional = functionals(2, &[("sum", &[(0, 1.0), (1, 2.0)])]);
        let reweighted = condition_gaussian_linear(
            &unit_pair(),
            &declaration(1),
            &other_functional,
            &[2.0],
            None,
            &ctx(),
        )
        .expect("conditions");
        assert_ne!(reference.law_identity(), reweighted.law_identity());
        // The posterior is a law of its own, not the base law.
        assert_ne!(reference.law_identity(), unit_pair().law_identity(&declaration(1)));
        assert_ne!(*reference.declaration(), declaration(1));
    }

    // Catches a posterior that loses its basis or its exact operations: the conditional of a
    // normal law is normal on the base law's ground, with its CDF declared.
    #[test]
    fn the_posterior_is_a_gaussian_law_on_the_base_basis() {
        let sum = functionals(2, &[("sum", &[(0, 1.0), (1, 1.0)])]);
        for basis in [
            NormalityBasis::DeclaredModelLaw,
            NormalityBasis::ExactConjugatePosterior,
            NormalityBasis::AsymptoticSamplingDistribution,
        ] {
            let base = gaussian(&[0.0, 0.0], &[1.0, 0.0, 0.0, 1.0], basis);
            let result =
                condition_gaussian_linear(&base, &declaration(1), &sum, &[2.0], None, &ctx())
                    .expect("conditions");
            let law = result.law();
            match &law {
                ResultLaw::Gaussian(gaussian) => assert_eq!(gaussian.basis(), basis),
                other => panic!("expected a Gaussian law, got {other:?}"),
            }
            assert!(law.declares(Operation::Cdf) && law.declares(Operation::Quantile));
            // X1 | X1 + X2 = 2 is N(1, 1/2): its CDF at the mean is one half.
            let first = AggregateOperator::from_rows(
                2,
                vec![RowSpec::new("x1", RowKind::Weighted, vec![(0, 1.0)])],
            )
            .expect("first")
            .row_functional(0)
            .expect("functional");
            let cdf = law.cdf(&first, 1.0).expect("declared");
            close(cdf, 0.5, 1e-14);
        }
    }

    // Catches a non-Gaussian law being conditioned as if it were one.
    #[test]
    fn a_non_gaussian_base_is_refused() {
        let sum = functionals(2, &[("sum", &[(0, 1.0), (1, 1.0)])]);
        let moments = ResultLaw::Moments(
            MomentsLaw::new(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]).expect("moments"),
        );
        let error =
            condition_gaussian_linear(&moments, &declaration(1), &sum, &[1.0], None, &ctx())
                .expect_err("moments declare no distribution");
        assert_eq!(error, LinearConditioningError::NotGaussian { form: LawForm::Moments });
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
        let base = gaussian(&[0.0; 4], &identity_matrix(4), NormalityBasis::DeclaredModelLaw);
        let error =
            condition_gaussian_linear(&base, &declaration(1), &operator, &[1.0, 1.0], None, &ctx())
                .expect_err("incomplete");
        assert!(error.to_string().contains("q[1]"));
    }

    fn identity_matrix(n: usize) -> Vec<f64> {
        (0..n * n).map(|i| if i / n == i % n { 1.0 } else { 0.0 }).collect()
    }

    // Catches a cancelled run that still allocates and computes.
    #[test]
    fn a_cancelled_context_is_refused_before_any_work() {
        let context = ctx();
        context.cancellation.cancel();
        let sum = functionals(2, &[("sum", &[(0, 1.0), (1, 1.0)])]);
        let error =
            condition_gaussian_linear(&unit_pair(), &declaration(1), &sum, &[1.0], None, &context)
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
        let law = aligned(lattice(), 2);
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

    // Catches a silent resample or a kept key: the result is the same 16 draws carrying the
    // weights (10 of them 1/10, six of them zero), and a reweighted set is not the rows of the
    // original, so its key differs and the two are not jointly usable.
    #[test]
    fn conditioning_on_intervals_carries_weights_and_derives_the_key() {
        let law = aligned(lattice(), 2);
        let sum = functionals(2, &[("sum", &[(0, 1.0), (1, 1.0)])]);
        let x1 = functionals(2, &[("x1", &[(0, 1.0)])]);
        let result =
            condition_draws_on_intervals(&law, &sum, &[(2.0, 4.0)], &x1, &ctx()).expect("weights");
        assert_eq!(result.law().values(), law.values());
        let weights = result.law().weights().expect("weights are carried");
        assert_eq!(weights.iter().filter(|w| **w > 0.0).count(), 10);
        assert_eq!(weights.iter().filter(|w| **w == 0.0).count(), 6);
        assert_ne!(result.law().alignment(), law.alignment());
        assert!(!jointly_usable(result.law().alignment(), law.alignment()));
        // The same evidence from the same key gives the same key; other evidence another.
        let again =
            condition_draws_on_intervals(&law, &sum, &[(2.0, 4.0)], &x1, &ctx()).expect("weights");
        assert_eq!(again.law().alignment(), result.law().alignment());
        let other =
            condition_draws_on_intervals(&law, &sum, &[(2.0, 5.0)], &x1, &ctx()).expect("weights");
        assert_ne!(other.law().alignment(), result.law().alignment());
    }

    // Catches ignored input weights. Draws 0, 1, 2 with input weights 1, 2, 1 and evidence
    // 0.5 <= x <= 2.5 accept x = 1 and x = 2: combined weights (0, 2, 1) normalise to
    // (0, 2/3, 1/3), the mean is 2/3 + 2/3 = 4/3, and the evidence probability is the accepted
    // input mass over the total, 3/4.
    #[test]
    fn input_weights_multiply_into_the_evidence_weights() {
        let data = DrawsLaw::new(
            vec![0.0, 1.0, 2.0],
            1,
            Some(vec![1.0, 2.0, 1.0]),
            AlignmentKey::DeclaredBlock(digest()),
        )
        .expect("draws");
        let x = functionals(1, &[("x", &[(0, 1.0)])]);
        let result =
            condition_draws_on_intervals(&data, &x, &[(0.5, 2.5)], &x, &ctx()).expect("weights");
        close(result.means()[0], 4.0 / 3.0, 1e-14);
        let weights = result.weights();
        close(weights[0], 0.0, 0.0);
        close(weights[1], 2.0 / 3.0, 1e-14);
        close(weights[2], 1.0 / 3.0, 1e-14);
        match result.evidence() {
            EvidenceEstimate::Probability { estimate, .. } => close(estimate, 0.75, 1e-15),
            other => panic!("expected a probability, got {other:?}"),
        }
    }

    // Catches pairing across unaligned rows: a draw set that pairs with nothing is refused by
    // every kernel.
    #[test]
    fn unaligned_draws_are_refused() {
        let data = DrawsLaw::new(vec![0.0, 1.0, 2.0, 3.0], 2, None, AlignmentKey::Unaligned)
            .expect("draws");
        let x = functionals(2, &[("x", &[(0, 1.0)])]);
        let expected = LinearConditioningError::Draws(DrawLawError::NotAligned);
        assert_eq!(
            condition_draws_on_intervals(&data, &x, &[(0.0, 1.0)], &x, &ctx())
                .expect_err("refused"),
            expected
        );
        assert_eq!(
            condition_draws_on_values(&data, &x, &[0.0], &[1.0], &x, &ctx()).expect_err("refused"),
            expected
        );
        assert_eq!(
            gaussian_linear_update(&data, &x, &[0.0], None, None, &x, &ctx()).expect_err("refused"),
            expected
        );
    }

    // Catches zero-acceptance returning NaN: no pair sums to 10.
    #[test]
    fn interval_evidence_no_draw_satisfies_is_refused_with_the_probability_bound() {
        let law = aligned(lattice(), 2);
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
        let law = aligned(vec![0.0, 1.0, 2.0], 1);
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

    // Independent likelihoods retain the pairing among a sample slot, its input
    // weight, each evidence coordinate, and the matching noise variance.
    #[test]
    fn weighted_evidence_binds_values_noise_and_sample_coordinates() {
        let law = DrawsLaw::new(
            vec![0.0, 1.0, 1.0, 0.0, 2.0, 2.0],
            2,
            Some(vec![1.0, 2.0, 3.0]),
            AlignmentKey::DeclaredBlock(digest()),
        )
        .unwrap();
        let both = functionals(2, &[("x", &[(0, 1.0)]), ("y", &[(1, 1.0)])]);
        let x = functionals(2, &[("x", &[(0, 1.0)])]);
        let conditioned =
            condition_draws_on_values(&law, &both, &[0.0, 1.0], &[1.0, 4.0], &x, &ctx()).unwrap();
        let raw = [1.0, 2.0 * (-0.625_f64).exp(), 3.0 * (-2.125_f64).exp()];
        let total: f64 = raw.iter().sum();
        for (got, expected) in conditioned.weights().iter().zip(raw) {
            close(*got, expected / total, 1e-13);
        }
        close(conditioned.means()[0], (raw[1] + 2.0 * raw[2]) / total, 1e-13);
        let repeat =
            condition_draws_on_values(&law, &both, &[0.0, 1.0], &[1.0, 4.0], &x, &ctx()).unwrap();
        assert_eq!(conditioned.law().alignment(), repeat.law().alignment());
        let reassigned =
            condition_draws_on_values(&law, &both, &[1.0, 0.0], &[1.0, 4.0], &x, &ctx()).unwrap();
        let noise_reassigned =
            condition_draws_on_values(&law, &both, &[0.0, 1.0], &[4.0, 1.0], &x, &ctx()).unwrap();
        assert_ne!(conditioned.law().alignment(), reassigned.law().alignment());
        assert_ne!(conditioned.law().alignment(), noise_reassigned.law().alignment());
        assert!(condition_draws_on_values(&law, &both, &[0.0], &[1.0, 4.0], &x, &ctx()).is_err());
        assert!(matches!(
            condition_draws_on_values(&law, &both, &[0.0, 1.0], &[1.0, 0.0], &x, &ctx()),
            Err(LinearConditioningError::ZeroNoiseLikelihood { .. })
        ));
    }

    // With four balanced slots the baseline covariance slope of b on a is
    // 1/2. Swapping the first two b values makes the slope zero, while each
    // marginal sample remains unchanged.
    #[test]
    fn linear_update_retains_cross_coordinate_sample_pairings() {
        let a = [-1.0, 1.0, -1.0, 1.0];
        let b = [0.5, 1.5, -1.5, -0.5];
        let mut reassigned_b = b;
        reassigned_b.swap(0, 1);
        let paired = aligned((0..4).flat_map(|i| [a[i], b[i]]).collect(), 2);
        let reassigned = aligned((0..4).flat_map(|i| [a[i], reassigned_b[i]]).collect(), 2);
        let evidence = functionals(2, &[("a", &[(0, 1.0)])]);
        let target = functionals(2, &[("b", &[(1, 1.0)])]);
        let baseline =
            gaussian_linear_update(&paired, &evidence, &[2.0], None, None, &target, &ctx())
                .unwrap();
        let altered =
            gaussian_linear_update(&reassigned, &evidence, &[2.0], None, None, &target, &ctx())
                .unwrap();
        for i in 0..4 {
            close(baseline.law().values()[2 * i], 2.0, 1e-13);
            close(baseline.law().values()[2 * i + 1], b[i] + (2.0 - a[i]) / 2.0, 1e-13);
            close(altered.law().values()[2 * i], 2.0, 1e-13);
            close(altered.law().values()[2 * i + 1], reassigned_b[i], 1e-13);
        }
        close(baseline.means()[0], 1.0, 1e-13);
        close(altered.means()[0], 0.0, 1e-13);
        assert!(
            gaussian_linear_update(&paired, &evidence, &[], None, None, &target, &ctx()).is_err()
        );
    }

    #[test]
    fn noisy_linear_update_binds_perturbations_to_draw_slots() {
        let a = [-1.0, 1.0, -1.0, 1.0];
        let b = [0.5, 1.5, -1.5, -0.5];
        let noise = [-0.5, 0.25, 0.5, -0.25];
        let law = aligned((0..4).flat_map(|i| [a[i], b[i]]).collect(), 2);
        let evidence = functionals(2, &[("a", &[(0, 1.0)])]);
        let targets = functionals(2, &[("a", &[(0, 1.0)]), ("b", &[(1, 1.0)])]);
        // Var(a)=4/3, Cov(b,a)=2/3, and R=2/3 give gains 2/3 and 1/3.
        let update = gaussian_linear_update(
            &law,
            &evidence,
            &[2.0],
            Some(&[2.0 / 3.0]),
            Some(&noise),
            &targets,
            &ctx(),
        )
        .unwrap();
        for i in 0..4 {
            let innovation = 2.0 - a[i] - noise[i];
            close(update.law().values()[2 * i], a[i] + 2.0 * innovation / 3.0, 1e-12);
            close(update.law().values()[2 * i + 1], b[i] + innovation / 3.0, 1e-12);
        }
        let order = [2, 0, 3, 1];
        let permuted = aligned(order.iter().flat_map(|&i| [a[i], b[i]]).collect(), 2);
        let paired_noise: Vec<_> = order.iter().map(|&i| noise[i]).collect();
        let paired = gaussian_linear_update(
            &permuted,
            &evidence,
            &[2.0],
            Some(&[2.0 / 3.0]),
            Some(&paired_noise),
            &targets,
            &ctx(),
        )
        .unwrap();
        for (row, &original) in order.iter().enumerate() {
            for col in 0..2 {
                close(
                    paired.law().values()[2 * row + col],
                    update.law().values()[2 * original + col],
                    1e-12,
                );
            }
        }
        let reassigned = gaussian_linear_update(
            &law,
            &evidence,
            &[2.0],
            Some(&[2.0 / 3.0]),
            Some(&paired_noise),
            &targets,
            &ctx(),
        )
        .unwrap();
        assert_ne!(update.law().alignment(), reassigned.law().alignment());
        for i in 0..4 {
            let innovation = 2.0 - a[i] - paired_noise[i];
            close(reassigned.law().values()[2 * i + 1], b[i] + innovation / 3.0, 1e-12);
        }
        assert!(matches!(
            gaussian_linear_update(
                &law,
                &evidence,
                &[2.0],
                Some(&[2.0 / 3.0]),
                Some(&noise[..3]),
                &targets,
                &ctx()
            ),
            Err(LinearConditioningError::Shape(_))
        ));
    }

    // Catches exact value evidence slipping through as a likelihood.
    #[test]
    fn zero_noise_value_evidence_on_draws_is_refused() {
        let law = aligned(vec![0.0, 1.0, 2.0], 1);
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
        let law = aligned(data, 2);
        let on_a = functionals(2, &[("a", &[(0, 1.0)])]);
        let b = functionals(2, &[("b", &[(1, 1.0)])]);
        let update =
            gaussian_linear_update(&law, &on_a, &[2.0], None, None, &b, &ctx()).expect("update");
        assert_eq!(update.label(), UpdateLabel::GaussianLinearApproximation);
        assert_eq!(update.rank(), 1);
        for i in 0..4 {
            close(update.law().values()[i * 2], 2.0, 1e-13);
            close(update.law().values()[i * 2 + 1], d[i] + 1.0, 1e-13);
        }
        close(update.means()[0], 1.0, 1e-13);
        assert_eq!(update.n_batches(), 2);
        close(update.standard_errors()[0], 1.0, 1e-13);
        // The result is a draw set under a derived key; whatever the input was, it declares
        // a sample and linear maps and no Gaussian operation.
        assert_ne!(update.law().alignment(), law.alignment());
        let published = ResultLaw::Draws(update.into_law());
        assert!(published.declares(Operation::Sample) && published.declares(Operation::LinearMap));
        for operation in [Operation::Cdf, Operation::Quantile, Operation::Density] {
            assert!(!published.declares(operation), "{operation} must not be declared");
        }
        assert!(published.cdf(&b.row_functional(0).expect("row"), 0.0).is_err());
    }

    // Catches a weighted input being updated with an unweighted covariance, silently.
    #[test]
    fn the_linear_update_refuses_weighted_draws() {
        let law = DrawsLaw::new(
            vec![0.0, 1.0, 2.0, 3.0],
            1,
            Some(vec![1.0, 2.0, 1.0, 2.0]),
            AlignmentKey::DeclaredBlock(digest()),
        )
        .expect("draws");
        let x = functionals(1, &[("x", &[(0, 1.0)])]);
        let error =
            gaussian_linear_update(&law, &x, &[1.0], None, None, &x, &ctx()).expect_err("weighted");
        assert_eq!(error, LinearConditioningError::WeightedDraws);
    }

    // Catches a noisy update without perturbations.
    #[test]
    fn a_noisy_linear_update_needs_its_perturbation_draws() {
        let law = aligned(vec![0.0, 1.0, 2.0, 3.0], 1);
        let x = functionals(1, &[("x", &[(0, 1.0)])]);
        let error = gaussian_linear_update(&law, &x, &[1.0], Some(&[0.5]), None, &x, &ctx())
            .expect_err("perturbations missing");
        assert!(matches!(error, LinearConditioningError::Shape(_)));
    }
}
