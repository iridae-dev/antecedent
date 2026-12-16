//! Conformal interval kernels over slices.
//!
//! Every kernel here takes plain slices of scores, predictions or outcomes and returns the
//! half-width (or correction) together with the finite-sample rank it came from, the premise the
//! guarantee rests on and the coverage bounds that premise supports; the caller computes the
//! conformity scores. The adapters at the end ([`conformal_from_laws`],
//! [`weighted_conformal_from_laws`], [`conformalized_quantile_from_laws`]) compute the scores
//! from per-case [`ResultLaw`]s, and only through the operations each law declares: a law that
//! does not declare the mean (or the quantile) is refused, never approximated from a sample.
//!
//! The constructions follow Vovk, Gammerman and Shafer (split), Romano, Patterson and Candès
//! (conformalized quantiles), Barber, Candès, Ramdas and Tibshirani (weighted) and Gibbs and
//! Candès (adaptive).
//!
//! # Guarantees
//!
//! * Split and quantile-based intervals cover at least `1 - alpha` marginally when the
//!   calibration rows and the test row are exchangeable and the predictor was fixed without the
//!   calibration rows. The upper bound `1 - alpha + 1 / (n + 1)` holds only when the scores are
//!   all distinct, and is reported only then.
//! * The weighted interval is the fixed-weights rule: the weights are fixed before the
//!   calibration outcomes are seen and the test point has weight one. It covers at least
//!   `1 - alpha - sum(w_i d_i) / (sum(w) + 1)` when each `d_i` is the total variation, in
//!   `[0, 1]`, of that calibration row's law from the test law. Without declared distances
//!   no bound is computed. A covariate-shift weight on the test point is not this rule.
//! * The adaptive recursion bounds `|mean(err) - alpha|` by
//!   `(max(alpha_1, 1 - alpha_1) + gamma) / (gamma * T)` for any 0/1 error sequence that is
//!   consistent with the recursion (a miss only while `alpha_t < 1`, a hit while `alpha_t <= 0`).
//! * No variant claims conditional coverage.
//!
//! # Cost
//!
//! Split and quantile intervals are `O(n log n)` time and `8 n` bytes. The weighted interval is
//! `O(n log n)` time and `16 n` bytes. The adaptive batch driver is `O(T log W)` comparisons plus
//! the `O(W)` memory moves of a sorted-vector insert and removal per step, and `16 min(W, T)`
//! bytes for the window plus the per-step outputs. Memory is admitted through the execution
//! context before it is allocated, and cancellation is polled on a stride.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cmp::Ordering;
use std::collections::VecDeque;

use antecedent_core::ExecutionContext;
use antecedent_core::execution::{AdmissionError, AdmissionLease};
use thiserror::Error;

use crate::StatsError;
use crate::result_law::{LawForm, LinearFunctional, Operation, ResultLaw, ResultLawError};

/// Rows between cancellation polls in a long loop.
const CANCEL_STRIDE: usize = 4096;

/// Why a conformal computation was refused or stopped.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum ConformalError {
    /// The method needs at least one row and was given none.
    #[error("{what} is empty; the method needs at least one row")]
    EmptyCalibration {
        /// The empty input.
        what: &'static str,
    },
    /// A value is NaN or infinite.
    #[error("{what} at index {index} is not finite")]
    NonFinite {
        /// The input holding the value.
        what: &'static str,
        /// Index of the first offending row.
        index: usize,
    },
    /// A value that must be non-negative is negative.
    #[error("{what} at index {index} is negative")]
    Negative {
        /// The input holding the value.
        what: &'static str,
        /// Index of the first offending row.
        index: usize,
    },
    /// The miscoverage level is not finite and strictly inside (0, 1).
    #[error("alpha {alpha} is not finite and strictly inside (0, 1)")]
    AlphaOutOfRange {
        /// The declared level.
        alpha: f64,
    },
    /// The step size is not finite and strictly positive.
    #[error("gamma {gamma} is not finite and strictly positive")]
    GammaOutOfRange {
        /// The declared step size.
        gamma: f64,
    },
    /// A geometric decay factor is not finite and inside (0, 1].
    #[error("rho {rho} is not finite and inside (0, 1]")]
    RhoOutOfRange {
        /// The declared factor.
        rho: f64,
    },
    /// Two inputs that must be row-aligned differ in length.
    #[error("{what} has {found} rows, expected {expected}")]
    LengthMismatch {
        /// The input with the wrong length.
        what: &'static str,
        /// The length it needed.
        expected: usize,
        /// The length it had.
        found: usize,
    },
    /// A declared total-variation distance is not finite or lies outside [0, 1].
    #[error("distance at index {index} is {value}, outside [0, 1]")]
    DistanceOutOfRange {
        /// Index of the offending row.
        index: usize,
        /// The declared distance.
        value: f64,
    },
    /// Every declared weight is zero, so no row carries mass.
    #[error("all declared weights are zero")]
    AllWeightsZero,
    /// A calibration row has a lower quantile above its upper quantile.
    #[error("calibration row {index} has a lower quantile above its upper quantile")]
    CrossedQuantiles {
        /// Index of the first offending row.
        index: usize,
    },
    /// A rolling window of zero rows holds no calibration set.
    #[error("the calibration window has zero rows")]
    ZeroWindow,
    /// The execution context was cancelled.
    #[error("cancelled")]
    Cancelled,
    /// The planned allocation does not fit the execution context's memory limit.
    #[error(
        "resource limit: conformal workspace needs {required_bytes} bytes, limit {limit_bytes}"
    )]
    ResourceLimit {
        /// Bytes the plan needs.
        required_bytes: u64,
        /// Bytes the context can still admit.
        limit_bytes: u64,
    },
    /// The context refused the admission for another reason.
    #[error("admission refused: {message}")]
    Admission {
        /// The admission error text.
        message: String,
    },
}

impl From<ConformalError> for StatsError {
    fn from(error: ConformalError) -> Self {
        match error {
            ConformalError::Cancelled => Self::Cancelled,
            ConformalError::ResourceLimit { required_bytes, limit_bytes } => {
                Self::ResourceLimit { message: "conformal workspace", required_bytes, limit_bytes }
            }
            other => Self::Backend(other.to_string()),
        }
    }
}

/// What an interval's guarantee rests on. The wrappers record it next to the interval.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ConformalPremise {
    /// Calibration and test rows are exchangeable, and the predictor (or quantile model) was fixed
    /// without the calibration rows.
    ExchangeableFixedPredictor,
    /// Rows are not exchangeable. The weights are fixed before the calibration outcomes are
    /// seen and the test point has weight one. The guarantee is up to a gap bounded by those
    /// weights and, when declared, total-variation distances.
    DeclaredWeights {
        /// Whether per-row total-variation distances were declared, so the gap is computed.
        distances_declared: bool,
    },
    /// No distributional assumption beyond a bounded step size; the guarantee is a long-run
    /// frequency over the sequence, not a coverage of any one interval.
    BoundedStepLongRunFrequency,
}

impl ConformalPremise {
    /// A stable short label for records.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::ExchangeableFixedPredictor => "exchangeable_fixed_predictor",
            Self::DeclaredWeights { distances_declared: true } => "declared_weights_and_distances",
            Self::DeclaredWeights { distances_declared: false } => "declared_weights",
            Self::BoundedStepLongRunFrequency => "bounded_step_long_run_frequency",
        }
    }
}

/// A coverage bound that is either computed or explicitly not computed.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum CoverageBound {
    /// The bound, a probability or a bound on one.
    Computed(f64),
    /// The premises needed to compute the bound were not met or not declared.
    NotComputed,
}

impl CoverageBound {
    /// The bound, or `None` when it was not computed.
    #[must_use]
    pub const fn value(&self) -> Option<f64> {
        match self {
            Self::Computed(value) => Some(*value),
            Self::NotComputed => None,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Shared finite-sample rank
// ---------------------------------------------------------------------------------------------

/// The finite-sample conformal rank for `n` calibration rows at miscoverage `alpha`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConformalRank {
    n: usize,
    k: usize,
    alpha: f64,
    minimum_calibration_size: usize,
}

impl ConformalRank {
    /// Number of calibration rows.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// The 1-indexed rank `ceil((n + 1)(1 - alpha))`, at least 1.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// The miscoverage level the rank was computed for.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Whether `k > n`: the quantile is `+infinity` and the interval is the whole line. That is
    /// an earned vacuous interval (its coverage is 1), not an error.
    #[must_use]
    pub const fn is_vacuous(&self) -> bool {
        self.k > self.n
    }

    /// The smallest calibration size `ceil(1 / alpha) - 1` at which the interval is finite.
    #[must_use]
    pub const fn minimum_calibration_size(&self) -> usize {
        self.minimum_calibration_size
    }
}

/// Ceiling that treats a value within rounding error of an integer as that integer.
///
/// A product such as `(n + 1) * (1 - alpha)` is an integer in exact arithmetic for a decimal
/// `alpha` like 0.1, yet the double nearest to `1 - alpha` times `n + 1` can land a few units in
/// the last place above it, and a plain `ceil` then returns one rank too many. Rounding error in
/// `1 - alpha` and in the product is below `4` units in the last place of the result, so a
/// distance to the nearest integer of at most `8 * EPSILON * max(|x|, 1)` is rounding, not a
/// genuine fraction. A genuine fraction in a conformal rank is at least `1 / 10^15` of the rank
/// for any `alpha` a caller writes with fewer than fifteen digits, far above that tolerance.
fn tolerant_ceil(x: f64) -> f64 {
    let nearest = x.round();
    if (x - nearest).abs() <= 8.0 * f64::EPSILON * x.abs().max(1.0) { nearest } else { x.ceil() }
}

/// `k` for a level already known to lie in (0, 1).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the product is positive and at most n + 1, so its ceiling is at least 1 and fits usize"
)]
fn rank_index(n: usize, alpha: f64) -> usize {
    let product = (n as f64 + 1.0) * (1.0 - alpha);
    tolerant_ceil(product).max(1.0) as usize
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "1 / alpha is at least 1; a cast beyond usize saturates, which is the right bound"
)]
fn minimum_size(alpha: f64) -> usize {
    (tolerant_ceil(1.0 / alpha) - 1.0).max(1.0) as usize
}

fn validate_alpha(alpha: f64) -> Result<(), ConformalError> {
    if alpha.is_finite() && alpha > 0.0 && alpha < 1.0 {
        Ok(())
    } else {
        Err(ConformalError::AlphaOutOfRange { alpha })
    }
}

/// The finite-sample rank `k = ceil((n + 1)(1 - alpha))` for `n` calibration rows.
///
/// `alpha` must be finite and strictly inside (0, 1). When `k > n` the rank is vacuous: the
/// quantile is `+infinity`, and [`ConformalRank::minimum_calibration_size`] is the size at which
/// it becomes finite. `n = 0` is allowed here and is vacuous.
pub fn conformal_rank(n: usize, alpha: f64) -> Result<ConformalRank, ConformalError> {
    validate_alpha(alpha)?;
    Ok(rank_for(n, alpha))
}

fn rank_for(n: usize, alpha: f64) -> ConformalRank {
    ConformalRank {
        n,
        k: rank_index(n, alpha),
        alpha,
        minimum_calibration_size: minimum_size(alpha),
    }
}

// ---------------------------------------------------------------------------------------------
// Admission, polling and validation helpers
// ---------------------------------------------------------------------------------------------

fn poll(ctx: &ExecutionContext, index: usize) -> Result<(), ConformalError> {
    if index.is_multiple_of(CANCEL_STRIDE) && ctx.cancellation.is_cancelled() {
        Err(ConformalError::Cancelled)
    } else {
        Ok(())
    }
}

/// Bytes of `count` elements of `width` bytes, saturating at `u64::MAX`.
fn bytes_of(count: usize, width: usize) -> u64 {
    let count = u64::try_from(count).unwrap_or(u64::MAX);
    let width = u64::try_from(width).unwrap_or(u64::MAX);
    count.saturating_mul(width)
}

/// Admit `bytes` of workspace; the returned lease is held for the kernel's duration.
fn admit(ctx: &ExecutionContext, bytes: u64) -> Result<AdmissionLease, ConformalError> {
    ctx.acquire_admission(0, bytes).map_err(|error| match error {
        AdmissionError::Cancelled => ConformalError::Cancelled,
        AdmissionError::ExceedsRemainder { remaining_bytes, .. } => {
            ConformalError::ResourceLimit { required_bytes: bytes, limit_bytes: remaining_bytes }
        }
        other => ConformalError::Admission { message: other.to_string() },
    })
}

/// Copy `values` after checking each is finite (and non-negative when `non_negative`). Negative
/// zero is normalised to zero so ordering and equality agree.
fn checked_copy(
    ctx: &ExecutionContext,
    values: &[f64],
    what: &'static str,
    non_negative: bool,
) -> Result<Vec<f64>, ConformalError> {
    let mut out = Vec::with_capacity(values.len());
    for (index, &value) in values.iter().enumerate() {
        poll(ctx, index)?;
        if !value.is_finite() {
            return Err(ConformalError::NonFinite { what, index });
        }
        if non_negative && value < 0.0 {
            return Err(ConformalError::Negative { what, index });
        }
        out.push(value + 0.0);
    }
    Ok(out)
}

/// Neumaier compensated running sum.
#[derive(Clone, Copy, Default)]
struct CompensatedSum {
    sum: f64,
    compensation: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) {
        let total = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.compensation += (self.sum - total) + value;
        } else {
            self.compensation += (value - total) + self.sum;
        }
        self.sum = total;
    }

    fn value(&self) -> f64 {
        self.sum + self.compensation
    }
}

// ---------------------------------------------------------------------------------------------
// Order statistic shared by split and quantile-based intervals
// ---------------------------------------------------------------------------------------------

struct OrderStatistic {
    rank: ConformalRank,
    value: f64,
    distinct: bool,
}

fn select_width(work: &mut [f64], alpha: f64) -> (ConformalRank, f64) {
    let rank = rank_for(work.len(), alpha);
    let value = if rank.is_vacuous() {
        f64::INFINITY
    } else {
        let (_, kth, _) = work.select_nth_unstable_by(rank.k() - 1, f64::total_cmp);
        *kth
    };
    (rank, value)
}

/// The `k`-th smallest of `work` (`+infinity` when `k > n`) and whether all values differ.
fn order_statistic(mut work: Vec<f64>, alpha: f64) -> OrderStatistic {
    let (rank, value) = select_width(&mut work, alpha);
    work.sort_unstable_by(f64::total_cmp);
    let distinct = work.windows(2).all(|pair| pair[0].total_cmp(&pair[1]) != Ordering::Equal);
    OrderStatistic { rank, value, distinct }
}

fn exchangeable_bounds(rank: &ConformalRank, distinct: bool) -> (f64, CoverageBound) {
    let lower = 1.0 - rank.alpha();
    let upper = if distinct && !rank.is_vacuous() {
        CoverageBound::Computed(lower + 1.0 / (rank.n() as f64 + 1.0))
    } else {
        CoverageBound::NotComputed
    };
    (lower, upper)
}

// ---------------------------------------------------------------------------------------------
// Split conformal
// ---------------------------------------------------------------------------------------------

/// A split-conformal half-width.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitConformal {
    half_width: f64,
    rank: ConformalRank,
    distinct: bool,
    lower_coverage: f64,
    upper_coverage: CoverageBound,
}

impl SplitConformal {
    /// The `k`-th smallest calibration score, or `+infinity` when the rank is vacuous.
    #[must_use]
    pub const fn half_width(&self) -> f64 {
        self.half_width
    }

    /// The rank and calibration size the half-width came from.
    #[must_use]
    pub const fn rank(&self) -> &ConformalRank {
        &self.rank
    }

    /// The 1-indexed rank used.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.rank.k()
    }

    /// Number of calibration rows.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.rank.n()
    }

    /// Whether the interval is the whole line.
    #[must_use]
    pub const fn is_vacuous(&self) -> bool {
        self.rank.is_vacuous()
    }

    /// Whether all calibration scores were distinct.
    #[must_use]
    pub const fn all_distinct(&self) -> bool {
        self.distinct
    }

    /// The marginal coverage lower bound `1 - alpha`, always valid under the premise.
    #[must_use]
    pub const fn coverage_lower_bound(&self) -> f64 {
        self.lower_coverage
    }

    /// The marginal coverage upper bound `1 - alpha + 1 / (n + 1)`, computed only when the scores
    /// were all distinct and the interval is finite.
    #[must_use]
    pub const fn coverage_upper_bound(&self) -> CoverageBound {
        self.upper_coverage
    }

    /// The premise the guarantee rests on.
    #[must_use]
    pub const fn premise(&self) -> ConformalPremise {
        ConformalPremise::ExchangeableFixedPredictor
    }

    /// The interval `[prediction - half_width, prediction + half_width]`.
    #[must_use]
    pub fn interval_around(&self, prediction: f64) -> (f64, f64) {
        if self.is_vacuous() {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            (prediction - self.half_width, prediction + self.half_width)
        }
    }
}

/// Split conformal: the `k`-th smallest (1-indexed) of the non-negative finite calibration
/// `scores`, with `k = ceil((n + 1)(1 - alpha))`.
///
/// Ties are resolved by value, so the result is deterministic and permutation invariant. The
/// working copy is admitted through `ctx` before it is allocated.
pub fn split_conformal(
    scores: &[f64],
    alpha: f64,
    ctx: &ExecutionContext,
) -> Result<SplitConformal, ConformalError> {
    with_split_scores(scores, alpha, ctx, |work| {
        let OrderStatistic { rank, value, distinct } = order_statistic(work, alpha);
        let (lower_coverage, upper_coverage) = exchangeable_bounds(&rank, distinct);
        SplitConformal { half_width: value, rank, distinct, lower_coverage, upper_coverage }
    })
}

/// The same split rank and half-width for callers that publish no
/// distinctness-dependent upper coverage bound.
///
/// # Errors
/// As for [`split_conformal`].
#[doc(hidden)]
pub fn split_rank_and_width(
    scores: &[f64],
    alpha: f64,
    ctx: &ExecutionContext,
) -> Result<(ConformalRank, f64), ConformalError> {
    with_split_scores(scores, alpha, ctx, |mut work| select_width(&mut work, alpha))
}

fn with_split_scores<T>(
    scores: &[f64],
    alpha: f64,
    ctx: &ExecutionContext,
    compute: impl FnOnce(Vec<f64>) -> T,
) -> Result<T, ConformalError> {
    validate_alpha(alpha)?;
    if scores.is_empty() {
        return Err(ConformalError::EmptyCalibration { what: "calibration scores" });
    }
    let _lease = admit(ctx, bytes_of(scores.len(), size_of::<f64>()))?;
    let work = checked_copy(ctx, scores, "calibration score", true)?;
    Ok(compute(work))
}

// ---------------------------------------------------------------------------------------------
// Conformalized quantile regression
// ---------------------------------------------------------------------------------------------

/// The bounds of a quantile-based interval at one test row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CqrBounds {
    lower: f64,
    upper: f64,
    crossed: bool,
}

impl CqrBounds {
    /// `q_lo - Q`, as computed.
    #[must_use]
    pub const fn lower(&self) -> f64 {
        self.lower
    }

    /// `q_hi + Q`, as computed.
    #[must_use]
    pub const fn upper(&self) -> f64 {
        self.upper
    }

    /// Whether the computed lower bound exceeds the computed upper bound. The bounds are
    /// reported as computed, never swapped.
    #[must_use]
    pub const fn crossed(&self) -> bool {
        self.crossed
    }
}

/// The correction of conformalized quantile regression.
#[derive(Clone, Debug, PartialEq)]
pub struct CqrCorrection {
    correction: f64,
    rank: ConformalRank,
    distinct: bool,
    lower_coverage: f64,
    upper_coverage: CoverageBound,
}

impl CqrCorrection {
    /// The correction `Q`, the `k`-th smallest of `max(q_lo - y, y - q_hi)`. It may be negative;
    /// it is `+infinity` when the rank is vacuous.
    #[must_use]
    pub const fn correction(&self) -> f64 {
        self.correction
    }

    /// The rank and calibration size the correction came from.
    #[must_use]
    pub const fn rank(&self) -> &ConformalRank {
        &self.rank
    }

    /// The 1-indexed rank used.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.rank.k()
    }

    /// Number of calibration rows.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.rank.n()
    }

    /// Whether the interval is the whole line.
    #[must_use]
    pub const fn is_vacuous(&self) -> bool {
        self.rank.is_vacuous()
    }

    /// Whether all calibration scores were distinct.
    #[must_use]
    pub const fn all_distinct(&self) -> bool {
        self.distinct
    }

    /// The marginal coverage lower bound `1 - alpha`.
    #[must_use]
    pub const fn coverage_lower_bound(&self) -> f64 {
        self.lower_coverage
    }

    /// The marginal coverage upper bound, computed only when the scores were all distinct and the
    /// interval is finite.
    #[must_use]
    pub const fn coverage_upper_bound(&self) -> CoverageBound {
        self.upper_coverage
    }

    /// The premise the guarantee rests on.
    #[must_use]
    pub const fn premise(&self) -> ConformalPremise {
        ConformalPremise::ExchangeableFixedPredictor
    }

    /// The interval `[q_lo - Q, q_hi + Q]` at one test row. A negative `Q` shrinks it; when that
    /// makes the bounds cross they are returned as computed with the crossing flagged.
    pub fn interval(&self, q_lo: f64, q_hi: f64) -> Result<CqrBounds, ConformalError> {
        if !q_lo.is_finite() {
            return Err(ConformalError::NonFinite { what: "test lower quantile", index: 0 });
        }
        if !q_hi.is_finite() {
            return Err(ConformalError::NonFinite { what: "test upper quantile", index: 0 });
        }
        let lower = q_lo - self.correction;
        let upper = q_hi + self.correction;
        Ok(CqrBounds { lower, upper, crossed: lower > upper })
    }
}

/// Conformalized quantile regression: scores `max(q_lo - y, y - q_hi)` over the calibration rows
/// (negative where the outcome lies inside the quantile band), then the same rank as split
/// conformal.
///
/// Refuses a calibration row with `q_lo > q_hi`, naming its index.
pub fn conformalized_quantile_correction(
    lower_quantiles: &[f64],
    upper_quantiles: &[f64],
    outcomes: &[f64],
    alpha: f64,
    ctx: &ExecutionContext,
) -> Result<CqrCorrection, ConformalError> {
    validate_alpha(alpha)?;
    let n = outcomes.len();
    if lower_quantiles.len() != n {
        return Err(ConformalError::LengthMismatch {
            what: "lower quantiles",
            expected: n,
            found: lower_quantiles.len(),
        });
    }
    if upper_quantiles.len() != n {
        return Err(ConformalError::LengthMismatch {
            what: "upper quantiles",
            expected: n,
            found: upper_quantiles.len(),
        });
    }
    if n == 0 {
        return Err(ConformalError::EmptyCalibration { what: "calibration rows" });
    }
    let _lease = admit(ctx, bytes_of(n, size_of::<f64>()))?;
    let mut scores = Vec::with_capacity(n);
    for index in 0..n {
        poll(ctx, index)?;
        let (lo, hi, y) = (lower_quantiles[index], upper_quantiles[index], outcomes[index]);
        if !lo.is_finite() {
            return Err(ConformalError::NonFinite { what: "lower quantile", index });
        }
        if !hi.is_finite() {
            return Err(ConformalError::NonFinite { what: "upper quantile", index });
        }
        if !y.is_finite() {
            return Err(ConformalError::NonFinite { what: "outcome", index });
        }
        if lo > hi {
            return Err(ConformalError::CrossedQuantiles { index });
        }
        let score = (lo - y).max(y - hi);
        if !score.is_finite() {
            return Err(ConformalError::NonFinite { what: "conformity score", index });
        }
        scores.push(score + 0.0);
    }
    let OrderStatistic { rank, value, distinct } = order_statistic(scores, alpha);
    let (lower_coverage, upper_coverage) = exchangeable_bounds(&rank, distinct);
    Ok(CqrCorrection { correction: value, rank, distinct, lower_coverage, upper_coverage })
}

// ---------------------------------------------------------------------------------------------
// Weighted (non-exchangeable) conformal
// ---------------------------------------------------------------------------------------------

/// Geometric rolling weights `w_i = rho^(age_i)` for `n` time-ordered rows, the last row having
/// age 0 (weight 1). `rho` must be finite and inside (0, 1].
pub fn geometric_weights(n: usize, rho: f64) -> Result<Vec<f64>, ConformalError> {
    if !(rho.is_finite() && rho > 0.0 && rho <= 1.0) {
        return Err(ConformalError::RhoOutOfRange { rho });
    }
    Ok((0..n).map(|i| rho.powf((n - 1 - i) as f64)).collect())
}

/// Hard-window weights for `n` time-ordered rows: the last `window` rows have weight 1 and the
/// others 0. A window longer than `n` weights every row 1. `window` must be at least 1.
pub fn window_weights(n: usize, window: usize) -> Result<Vec<f64>, ConformalError> {
    if window == 0 {
        return Err(ConformalError::ZeroWindow);
    }
    let first = n.saturating_sub(window);
    Ok((0..n).map(|i| if i >= first { 1.0 } else { 0.0 }).collect())
}

/// A weighted conformal half-width.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedConformal {
    half_width: f64,
    alpha: f64,
    n: usize,
    total_weight: f64,
    lower_coverage: CoverageBound,
    coverage_gap: CoverageBound,
    distances_declared: bool,
}

impl WeightedConformal {
    /// The smallest score whose cumulative normalized mass reaches `1 - alpha`, or `+infinity`
    /// when the masses on the scores sum to less than that (the rest sits at `+infinity`).
    #[must_use]
    pub const fn half_width(&self) -> f64 {
        self.half_width
    }

    /// Whether the interval is the whole line.
    #[must_use]
    pub fn is_vacuous(&self) -> bool {
        self.half_width.is_infinite()
    }

    /// The miscoverage level.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Number of calibration rows (including zero-weight rows).
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// The sum of the declared weights (the test point's weight 1 is not included).
    #[must_use]
    pub const fn total_weight(&self) -> f64 {
        self.total_weight
    }

    /// The guaranteed coverage lower bound `1 - alpha - sum(w_i d_i) / (sum(w) + 1)`, computed
    /// only when per-row distances were declared.
    #[must_use]
    pub const fn coverage_lower_bound(&self) -> CoverageBound {
        self.lower_coverage
    }

    /// The coverage gap `sum(w_i d_i) / (sum(w) + 1)`, computed only when distances were declared.
    #[must_use]
    pub const fn coverage_gap(&self) -> CoverageBound {
        self.coverage_gap
    }

    /// The premise the guarantee rests on.
    #[must_use]
    pub const fn premise(&self) -> ConformalPremise {
        ConformalPremise::DeclaredWeights { distances_declared: self.distances_declared }
    }

    /// The interval `[prediction - half_width, prediction + half_width]`.
    #[must_use]
    pub fn interval_around(&self, prediction: f64) -> (f64, f64) {
        if self.is_vacuous() {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            (prediction - self.half_width, prediction + self.half_width)
        }
    }
}

/// Weighted conformal. Calibration row `i` has finite `scores[i]` and declared non-negative
/// `weights[i]`; the test point has weight 1. The normalized masses are `w_i / (sum(w) + 1)` on
/// each score and `1 / (sum(w) + 1)` at `+infinity`, and the half-width is the smallest score
/// (ordered by score, then row index) whose cumulative mass reaches `1 - alpha`.
///
/// With every weight equal to 1 the masses are `1 / (n + 1)` and the answer equals
/// [`split_conformal`] on the same scores. The weights are fixed before the calibration
/// outcomes are seen. With declared `distances`, each the total variation in `[0, 1]` of that
/// calibration row's law from the test law, the coverage lower bound is
/// `1 - alpha - sum(w_i d_i) / (sum(w) + 1)`; without them it is not computed. The test point's
/// own covariate-shift weight is not an input.
///
/// A cumulative mass within rounding error of `1 - alpha` counts as reaching it, as in
/// [`conformal_rank`].
pub fn weighted_conformal(
    scores: &[f64],
    weights: &[f64],
    distances: Option<&[f64]>,
    alpha: f64,
    ctx: &ExecutionContext,
) -> Result<WeightedConformal, ConformalError> {
    validate_alpha(alpha)?;
    let n = scores.len();
    if weights.len() != n {
        return Err(ConformalError::LengthMismatch {
            what: "weights",
            expected: n,
            found: weights.len(),
        });
    }
    if let Some(distances) = distances
        && distances.len() != n
    {
        return Err(ConformalError::LengthMismatch {
            what: "distances",
            expected: n,
            found: distances.len(),
        });
    }
    if n == 0 {
        return Err(ConformalError::EmptyCalibration { what: "calibration scores" });
    }
    let _lease = admit(ctx, bytes_of(n, size_of::<(f64, usize)>()))?;

    let mut order: Vec<(f64, usize)> = Vec::with_capacity(n);
    let mut total = CompensatedSum::default();
    let mut weighted_distance = CompensatedSum::default();
    for index in 0..n {
        poll(ctx, index)?;
        let (score, weight) = (scores[index], weights[index]);
        if !score.is_finite() {
            return Err(ConformalError::NonFinite { what: "calibration score", index });
        }
        if !weight.is_finite() {
            return Err(ConformalError::NonFinite { what: "weight", index });
        }
        if weight < 0.0 {
            return Err(ConformalError::Negative { what: "weight", index });
        }
        if let Some(distances) = distances {
            let distance = distances[index];
            if !(distance.is_finite() && (0.0..=1.0).contains(&distance)) {
                return Err(ConformalError::DistanceOutOfRange { index, value: distance });
            }
            weighted_distance.add(weight * distance);
        }
        total.add(weight);
        order.push((score + 0.0, index));
    }
    let total_weight = total.value();
    if total_weight <= 0.0 {
        return Err(ConformalError::AllWeightsZero);
    }
    order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

    let denominator = total_weight + 1.0;
    let target = (1.0 - alpha) * denominator;
    let tolerance = 8.0 * f64::EPSILON * denominator.max(1.0);
    let mut cumulative = CompensatedSum::default();
    let mut half_width = f64::INFINITY;
    for (position, &(score, index)) in order.iter().enumerate() {
        poll(ctx, position)?;
        cumulative.add(weights[index]);
        if cumulative.value() >= target - tolerance {
            half_width = score;
            break;
        }
    }

    let (lower_coverage, coverage_gap) = if distances.is_some() {
        let gap = weighted_distance.value() / denominator;
        (CoverageBound::Computed(1.0 - alpha - gap), CoverageBound::Computed(gap))
    } else {
        (CoverageBound::NotComputed, CoverageBound::NotComputed)
    };
    Ok(WeightedConformal {
        half_width,
        alpha,
        n,
        total_weight,
        lower_coverage,
        coverage_gap,
        distances_declared: distances.is_some(),
    })
}

// ---------------------------------------------------------------------------------------------
// Adaptive conformal inference
// ---------------------------------------------------------------------------------------------

/// The level an adaptive interval is to be built at right now.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum AdaptiveLevel {
    /// `alpha_t <= 0`: the interval is the whole line.
    Infinite,
    /// `alpha_t >= 1`: the interval is empty.
    Empty,
    /// Use miscoverage level `alpha_t`, strictly inside (0, 1).
    Level(f64),
}

/// The width of one adaptive interval.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum AdaptiveWidth {
    /// A finite half-width.
    Finite(f64),
    /// The whole line.
    Infinite,
    /// No point is covered.
    Empty,
}

/// The state of the adaptive recursion `alpha_{t+1} = alpha_t + gamma * (alpha - err_t)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveConformalState {
    target_alpha: f64,
    gamma: f64,
    initial_alpha: f64,
    alpha_t: f64,
    count: u64,
    errors: u64,
}

impl AdaptiveConformalState {
    /// A state with target level `alpha` (strictly inside (0, 1)), declared step size `gamma`
    /// (finite, strictly positive) and `alpha_1 = alpha`.
    pub fn new(alpha: f64, gamma: f64) -> Result<Self, ConformalError> {
        Self::with_initial_alpha(alpha, gamma, alpha)
    }

    /// As [`Self::new`] with a declared starting level `initial_alpha` strictly inside (0, 1).
    pub fn with_initial_alpha(
        alpha: f64,
        gamma: f64,
        initial_alpha: f64,
    ) -> Result<Self, ConformalError> {
        validate_alpha(alpha)?;
        validate_alpha(initial_alpha)?;
        if !(gamma.is_finite() && gamma > 0.0) {
            return Err(ConformalError::GammaOutOfRange { gamma });
        }
        Ok(Self {
            target_alpha: alpha,
            gamma,
            initial_alpha,
            alpha_t: initial_alpha,
            count: 0,
            errors: 0,
        })
    }

    /// The target miscoverage level.
    #[must_use]
    pub const fn target_alpha(&self) -> f64 {
        self.target_alpha
    }

    /// The declared step size.
    #[must_use]
    pub const fn gamma(&self) -> f64 {
        self.gamma
    }

    /// The level the recursion started from.
    #[must_use]
    pub const fn initial_alpha(&self) -> f64 {
        self.initial_alpha
    }

    /// The current level `alpha_t`.
    #[must_use]
    pub const fn alpha_t(&self) -> f64 {
        self.alpha_t
    }

    /// Steps taken.
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Steps whose interval missed.
    #[must_use]
    pub const fn errors(&self) -> u64 {
        self.errors
    }

    /// The realised miscoverage frequency, or `None` before any step.
    #[must_use]
    pub fn error_frequency(&self) -> Option<f64> {
        (self.count > 0).then(|| self.errors as f64 / self.count as f64)
    }

    /// The premise the guarantee rests on.
    #[must_use]
    pub const fn premise(&self) -> ConformalPremise {
        ConformalPremise::BoundedStepLongRunFrequency
    }

    /// The level to build the next interval at.
    #[must_use]
    pub fn interval_level(&self) -> AdaptiveLevel {
        if self.alpha_t <= 0.0 {
            AdaptiveLevel::Infinite
        } else if self.alpha_t >= 1.0 {
            AdaptiveLevel::Empty
        } else {
            AdaptiveLevel::Level(self.alpha_t)
        }
    }

    /// Apply `alpha_{t+1} = alpha_t + gamma * (alpha - err_t)` with `err_t = 1` on a miss.
    pub fn update(&mut self, covered: bool) {
        let miss = if covered { 0.0 } else { 1.0 };
        self.alpha_t += self.gamma * (self.target_alpha - miss);
        self.count += 1;
        self.errors += u64::from(!covered);
    }

    /// The deterministic bound `(max(alpha_1, 1 - alpha_1) + gamma) / (gamma * T)` on
    /// `|mean(err) - alpha|` after `T = count` steps, or `None` before any step. It holds for any
    /// error sequence in which a miss occurs only while `alpha_t < 1` and a hit while `alpha_t <= 0`.
    #[must_use]
    pub fn long_run_bound(&self) -> Option<f64> {
        (self.count > 0).then(|| {
            (self.initial_alpha.max(1.0 - self.initial_alpha) + self.gamma)
                / (self.gamma * self.count as f64)
        })
    }
}

/// The result of running the adaptive recursion over a time-ordered sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptiveRun {
    widths: Vec<AdaptiveWidth>,
    covered: Vec<bool>,
    final_state: AdaptiveConformalState,
    window: usize,
}

impl AdaptiveRun {
    /// The interval width used at each step.
    #[must_use]
    pub fn widths(&self) -> &[AdaptiveWidth] {
        &self.widths
    }

    /// Whether each step's outcome was covered.
    #[must_use]
    pub fn covered(&self) -> &[bool] {
        &self.covered
    }

    /// The state after the last step.
    #[must_use]
    pub const fn final_state(&self) -> &AdaptiveConformalState {
        &self.final_state
    }

    /// The declared calibration window length.
    #[must_use]
    pub const fn window(&self) -> usize {
        self.window
    }

    /// The premise the guarantee rests on.
    #[must_use]
    pub const fn premise(&self) -> ConformalPremise {
        ConformalPremise::BoundedStepLongRunFrequency
    }
}

/// Run adaptive conformal inference over time-ordered `(prediction, outcome)` pairs.
///
/// At each step the calibration set is the absolute residuals `|y - prediction|` of the last
/// `window` earlier steps. The interval is built at the level the state gives: the conformal
/// quantile of the window at `alpha_t`, the whole line when `alpha_t <= 0` or when the window is
/// too small for the rank, and empty when `alpha_t >= 1`. The outcome is then scored (an empty
/// interval misses, an infinite one covers), the state is updated and the residual enters the
/// window. `state` is the starting state (a fresh one, or one carried from earlier steps).
///
/// The window is a sorted vector kept by binary-search insertion and removal beside a queue of
/// arrival order: each step costs `O(log W)` comparisons and an `O(W)` memory move, and reading
/// the `k`-th smallest is `O(1)`. Memory is `16 min(W, T)` bytes plus the outputs, admitted
/// through `ctx` before allocation; cancellation is polled every 4096 steps.
pub fn adaptive_conformal_run(
    predictions: &[f64],
    outcomes: &[f64],
    window: usize,
    state: AdaptiveConformalState,
    ctx: &ExecutionContext,
) -> Result<AdaptiveRun, ConformalError> {
    let steps = predictions.len();
    if outcomes.len() != steps {
        return Err(ConformalError::LengthMismatch {
            what: "outcomes",
            expected: steps,
            found: outcomes.len(),
        });
    }
    if window == 0 {
        return Err(ConformalError::ZeroWindow);
    }
    for index in 0..steps {
        poll(ctx, index)?;
        if !predictions[index].is_finite() {
            return Err(ConformalError::NonFinite { what: "prediction", index });
        }
        if !outcomes[index].is_finite() {
            return Err(ConformalError::NonFinite { what: "outcome", index });
        }
        if !(outcomes[index] - predictions[index]).is_finite() {
            return Err(ConformalError::NonFinite { what: "residual", index });
        }
    }
    let capacity = window.min(steps);
    let bytes = bytes_of(capacity, 2 * size_of::<f64>())
        .saturating_add(bytes_of(steps, size_of::<AdaptiveWidth>() + size_of::<bool>()));
    let _lease = admit(ctx, bytes)?;

    let mut state = state;
    let mut widths = Vec::with_capacity(steps);
    let mut covered = Vec::with_capacity(steps);
    let mut arrival: VecDeque<f64> = VecDeque::with_capacity(capacity);
    let mut sorted: Vec<f64> = Vec::with_capacity(capacity);
    for step in 0..steps {
        poll(ctx, step)?;
        let width = match state.interval_level() {
            AdaptiveLevel::Infinite => AdaptiveWidth::Infinite,
            AdaptiveLevel::Empty => AdaptiveWidth::Empty,
            AdaptiveLevel::Level(level) => {
                let k = rank_index(sorted.len(), level);
                match sorted.get(k - 1) {
                    Some(&quantile) => AdaptiveWidth::Finite(quantile),
                    None => AdaptiveWidth::Infinite,
                }
            }
        };
        let residual = (outcomes[step] - predictions[step]).abs();
        let hit = match width {
            AdaptiveWidth::Finite(half_width) => residual <= half_width,
            AdaptiveWidth::Infinite => true,
            AdaptiveWidth::Empty => false,
        };
        widths.push(width);
        covered.push(hit);
        state.update(hit);
        if arrival.len() == window
            && let Some(oldest) = arrival.pop_front()
            && let Ok(position) = sorted.binary_search_by(|value| value.total_cmp(&oldest))
        {
            sorted.remove(position);
        }
        let position = sorted.partition_point(|value| value.total_cmp(&residual).is_lt());
        sorted.insert(position, residual);
        arrival.push_back(residual);
    }
    Ok(AdaptiveRun { widths, covered, final_state: state, window })
}

// ---------------------------------------------------------------------------------------------
// Intervals from result laws
// ---------------------------------------------------------------------------------------------

impl ConformalPremise {
    /// The premise as a sentence, for a record that states what the interval rests on.
    #[must_use]
    pub const fn statement(&self) -> &'static str {
        match self {
            Self::ExchangeableFixedPredictor => {
                "the calibration rows and the test row are exchangeable, and the predictor was \
                 fixed without the calibration rows"
            }
            Self::DeclaredWeights { distances_declared: true } => {
                "the weights are fixed before the calibration outcomes are seen and the test \
                 point has weight one: the rows are not assumed exchangeable, and coverage holds \
                 up to the gap sum(w_i d_i) / (sum(w) + 1), where each d_i in [0, 1] is the total \
                 variation of that calibration row's law from the test law"
            }
            Self::DeclaredWeights { distances_declared: false } => {
                "the weights are fixed before the calibration outcomes are seen and the test \
                 point has weight one: the rows are not assumed exchangeable, and no \
                 total-variation distances were declared, so the coverage gap is not computed"
            }
            Self::BoundedStepLongRunFrequency => {
                "no distributional assumption: the guarantee is a long-run frequency of miss \
                 over the sequence"
            }
        }
    }
}

/// Why an interval could not be built from result laws.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum LawConformalError {
    /// A conformal kernel refused.
    #[error(transparent)]
    Conformal(#[from] ConformalError),
    /// A law does not declare the operation the interval needs. Nothing was approximated from
    /// another operation.
    #[error("case {index}: the {form} law does not declare {operation}")]
    UndeclaredOperation {
        /// Position of the law in the slice supplied (zero for a single test law).
        index: usize,
        /// The form of the law.
        form: LawForm,
        /// The operation the interval needs.
        operation: Operation,
    },
    /// A law has more than one coordinate; an interval is for a scalar outcome.
    #[error("case {index}: the law has {dimension} coordinates, an interval needs one")]
    NotScalar {
        /// Position of the law in the slice supplied (zero for a single test law).
        index: usize,
        /// Its number of coordinates.
        dimension: usize,
    },
    /// A declared operation failed for these parameters.
    #[error("case {index}: {source}")]
    Law {
        /// Position of the law in the slice supplied (zero for a single test law).
        index: usize,
        /// The refusal of the law.
        source: ResultLawError,
    },
    /// The quantile levels are not `0 < lower < upper < 1`.
    #[error("quantile levels {lower} and {upper} are not 0 < lower < upper < 1")]
    InvalidLevels {
        /// The lower level.
        lower: f64,
        /// The upper level.
        upper: f64,
    },
}

/// Which construction a law-based interval is.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum LawConformalVariant {
    /// Split conformal on the absolute residual about each law's declared mean.
    AbsoluteResidual,
    /// Weighted conformal on the absolute residual about each law's declared mean, with
    /// declared weights.
    WeightedAbsoluteResidual,
    /// Conformalized quantile regression from each law's declared quantiles at two levels. The
    /// quantile of a law whose quantile is a bracket enters as the midpoint of the bracket.
    ConformalizedQuantile {
        /// The lower level.
        lower_level: f64,
        /// The upper level.
        upper_level: f64,
        /// The bracket tolerance the quantiles were asked at.
        tolerance: f64,
    },
}

/// The interval construction calibrated from result laws: the half-width (or correction), the
/// premise it rests on, the calibration size and the rank used.
#[derive(Clone, Debug, PartialEq)]
pub struct LawConformal {
    variant: LawConformalVariant,
    premise: ConformalPremise,
    alpha: f64,
    calibration_count: usize,
    rank: Option<usize>,
    width: f64,
    lower_coverage: CoverageBound,
    coverage_gap: CoverageBound,
}

impl LawConformal {
    /// The construction.
    #[must_use]
    pub const fn variant(&self) -> LawConformalVariant {
        self.variant
    }

    /// The exchangeability or dependence premise the interval rests on.
    #[must_use]
    pub const fn premise(&self) -> ConformalPremise {
        self.premise
    }

    /// The miscoverage level.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// The number of calibration observations.
    #[must_use]
    pub const fn calibration_count(&self) -> usize {
        self.calibration_count
    }

    /// The 1-indexed rank used, for the variants defined by a rank; `None` for the weighted
    /// variant, whose half-width is a weighted quantile.
    #[must_use]
    pub const fn rank(&self) -> Option<usize> {
        self.rank
    }

    /// The half-width (absolute-residual variants) or the correction (quantile variant);
    /// `+infinity` when the interval is the whole line.
    #[must_use]
    pub const fn width(&self) -> f64 {
        self.width
    }

    /// Whether the interval is the whole line.
    #[must_use]
    pub fn is_vacuous(&self) -> bool {
        self.width.is_infinite()
    }

    /// The marginal coverage lower bound the premise supports.
    #[must_use]
    pub const fn coverage_lower_bound(&self) -> CoverageBound {
        self.lower_coverage
    }

    /// The coverage gap of the weighted variant, when distances were declared.
    #[must_use]
    pub const fn coverage_gap(&self) -> CoverageBound {
        self.coverage_gap
    }

    /// The interval for one test law, through the operations the variant calibrated on: the
    /// declared mean for the absolute-residual variants, the declared quantiles for the
    /// quantile variant. A test law that does not declare them is refused.
    ///
    /// # Errors
    /// [`LawConformalError::UndeclaredOperation`], [`LawConformalError::NotScalar`] and
    /// [`LawConformalError::Law`].
    pub fn interval_for(
        &self,
        law: &ResultLaw,
        ctx: &ExecutionContext,
    ) -> Result<LawInterval, LawConformalError> {
        let (lower, upper, crossed) = match self.variant {
            LawConformalVariant::AbsoluteResidual
            | LawConformalVariant::WeightedAbsoluteResidual => {
                let mean = scalar_mean(law, 0)?;
                (mean - self.width, mean + self.width, false)
            }
            LawConformalVariant::ConformalizedQuantile { lower_level, upper_level, tolerance } => {
                let lo = scalar_quantile(law, 0, lower_level, tolerance, ctx)?;
                let hi = scalar_quantile(law, 0, upper_level, tolerance, ctx)?;
                let (lower, upper) = (lo - self.width, hi + self.width);
                (lower, upper, lower > upper)
            }
        };
        Ok(LawInterval {
            lower,
            upper,
            crossed,
            premise: self.premise,
            variant: self.variant,
            calibration_count: self.calibration_count,
            rank: self.rank,
        })
    }
}

/// An interval and the premise it rests on. It makes no claim of conditional coverage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LawInterval {
    lower: f64,
    upper: f64,
    crossed: bool,
    premise: ConformalPremise,
    variant: LawConformalVariant,
    calibration_count: usize,
    rank: Option<usize>,
}

impl LawInterval {
    /// The lower end, `-infinity` for the whole line.
    #[must_use]
    pub const fn lower(&self) -> f64 {
        self.lower
    }

    /// The upper end, `+infinity` for the whole line.
    #[must_use]
    pub const fn upper(&self) -> f64 {
        self.upper
    }

    /// Whether the quantile variant's bounds crossed (a negative correction larger than half
    /// the band). They are returned as computed.
    #[must_use]
    pub const fn crossed(&self) -> bool {
        self.crossed
    }

    /// The exchangeability or dependence premise the interval rests on.
    #[must_use]
    pub const fn premise(&self) -> ConformalPremise {
        self.premise
    }

    /// The premise as a sentence.
    #[must_use]
    pub const fn assumption(&self) -> &'static str {
        self.premise.statement()
    }

    /// The construction.
    #[must_use]
    pub const fn variant(&self) -> LawConformalVariant {
        self.variant
    }

    /// The number of calibration observations.
    #[must_use]
    pub const fn calibration_count(&self) -> usize {
        self.calibration_count
    }

    /// The 1-indexed rank used, when the variant has one.
    #[must_use]
    pub const fn rank(&self) -> Option<usize> {
        self.rank
    }
}

fn require_scalar_declared(
    law: &ResultLaw,
    index: usize,
    operation: Operation,
) -> Result<(), LawConformalError> {
    if !law.declares(operation) {
        return Err(LawConformalError::UndeclaredOperation { index, form: law.form(), operation });
    }
    if law.dimension() != 1 {
        return Err(LawConformalError::NotScalar { index, dimension: law.dimension() });
    }
    Ok(())
}

/// The declared mean of a one-coordinate law.
fn scalar_mean(law: &ResultLaw, index: usize) -> Result<f64, LawConformalError> {
    require_scalar_declared(law, index, Operation::Mean)?;
    let mean = law.mean().map_err(|source| LawConformalError::Law { index, source })?;
    Ok(mean[0])
}

/// The declared quantile of a one-coordinate law at level `p`: the midpoint of the certified
/// bracket (the value itself for a closed-form quantile).
fn scalar_quantile(
    law: &ResultLaw,
    index: usize,
    p: f64,
    tolerance: f64,
    ctx: &ExecutionContext,
) -> Result<f64, LawConformalError> {
    require_scalar_declared(law, index, Operation::Quantile)?;
    let functional = LinearFunctional::coordinate(1, 0)
        .map_err(|source| LawConformalError::Law { index, source })?;
    let bracket = law
        .quantile(&functional, p, tolerance, ctx)
        .map_err(|source| LawConformalError::Law { index, source })?;
    Ok(bracket.midpoint())
}

fn check_rows(laws: &[ResultLaw], outcomes: &[f64]) -> Result<(), LawConformalError> {
    if laws.len() != outcomes.len() {
        return Err(ConformalError::LengthMismatch {
            what: "outcomes",
            expected: laws.len(),
            found: outcomes.len(),
        }
        .into());
    }
    Ok(())
}

/// The absolute residuals `|y_i - mean_i|` about the declared mean of each calibration law.
fn absolute_residuals(
    laws: &[ResultLaw],
    outcomes: &[f64],
    ctx: &ExecutionContext,
) -> Result<(Vec<f64>, AdmissionLease), LawConformalError> {
    check_rows(laws, outcomes)?;
    let lease = admit(ctx, bytes_of(laws.len(), size_of::<f64>()))?;
    let mut scores = Vec::with_capacity(laws.len());
    for (index, (law, &outcome)) in laws.iter().zip(outcomes).enumerate() {
        poll(ctx, index)?;
        if !outcome.is_finite() {
            return Err(ConformalError::NonFinite { what: "outcome", index }.into());
        }
        scores.push((outcome - scalar_mean(law, index)?).abs());
    }
    Ok((scores, lease))
}

/// Split conformal on the absolute residual about each calibration law's declared mean.
///
/// `laws[i]` is the predictive law of calibration case `i`, fixed before the case, and
/// `outcomes[i]` its realised outcome. The premise is exchangeability of the calibration cases
/// and the test case with a predictor fixed without them; the caller establishes that, the
/// kernel states it on the result.
///
/// # Errors
/// [`LawConformalError::UndeclaredOperation`] for a law that does not declare its mean (a
/// retained-draw law, whose mean is an empirical statement); [`LawConformalError::NotScalar`];
/// the refusals of [`split_conformal`].
pub fn conformal_from_laws(
    laws: &[ResultLaw],
    outcomes: &[f64],
    alpha: f64,
    ctx: &ExecutionContext,
) -> Result<LawConformal, LawConformalError> {
    validate_alpha(alpha)?;
    let (scores, _lease) = absolute_residuals(laws, outcomes, ctx)?;
    let split = split_conformal(&scores, alpha, ctx)?;
    Ok(LawConformal {
        variant: LawConformalVariant::AbsoluteResidual,
        premise: split.premise(),
        alpha,
        calibration_count: split.n(),
        rank: Some(split.k()),
        width: split.half_width(),
        lower_coverage: CoverageBound::Computed(split.coverage_lower_bound()),
        coverage_gap: CoverageBound::NotComputed,
    })
}

/// Weighted conformal on the absolute residual about each calibration law's declared mean,
/// with the declared `weights` (and optionally total-variation `distances`, which make the
/// coverage gap computable).
///
/// # Errors
/// As [`conformal_from_laws`], and the refusals of [`weighted_conformal`].
pub fn weighted_conformal_from_laws(
    laws: &[ResultLaw],
    outcomes: &[f64],
    weights: &[f64],
    distances: Option<&[f64]>,
    alpha: f64,
    ctx: &ExecutionContext,
) -> Result<LawConformal, LawConformalError> {
    validate_alpha(alpha)?;
    let (scores, _lease) = absolute_residuals(laws, outcomes, ctx)?;
    let weighted = weighted_conformal(&scores, weights, distances, alpha, ctx)?;
    Ok(LawConformal {
        variant: LawConformalVariant::WeightedAbsoluteResidual,
        premise: weighted.premise(),
        alpha,
        calibration_count: weighted.n(),
        rank: None,
        width: weighted.half_width(),
        lower_coverage: weighted.coverage_lower_bound(),
        coverage_gap: weighted.coverage_gap(),
    })
}

/// Conformalized quantile regression from each calibration law's declared quantiles at
/// `lower_level` and `upper_level`; a law whose quantile is a certified bracket (a mixture)
/// contributes the midpoint of a bracket no wider than `tolerance`. The premise is as for
/// [`conformal_from_laws`].
///
/// # Errors
/// [`LawConformalError::UndeclaredOperation`] for a law that does not declare its quantile (a
/// moments-only law, a product or a retained-draw law); [`LawConformalError::InvalidLevels`];
/// [`LawConformalError::NotScalar`]; the refusals of [`conformalized_quantile_correction`].
pub fn conformalized_quantile_from_laws(
    laws: &[ResultLaw],
    outcomes: &[f64],
    lower_level: f64,
    upper_level: f64,
    tolerance: f64,
    alpha: f64,
    ctx: &ExecutionContext,
) -> Result<LawConformal, LawConformalError> {
    validate_alpha(alpha)?;
    let levels_ok = lower_level.is_finite()
        && upper_level.is_finite()
        && 0.0 < lower_level
        && lower_level < upper_level
        && upper_level < 1.0;
    if !levels_ok {
        return Err(LawConformalError::InvalidLevels { lower: lower_level, upper: upper_level });
    }
    check_rows(laws, outcomes)?;
    let _lease = admit(ctx, bytes_of(laws.len().saturating_mul(2), size_of::<f64>()))?;
    let mut lower = Vec::with_capacity(laws.len());
    let mut upper = Vec::with_capacity(laws.len());
    for (index, law) in laws.iter().enumerate() {
        poll(ctx, index)?;
        lower.push(scalar_quantile(law, index, lower_level, tolerance, ctx)?);
        upper.push(scalar_quantile(law, index, upper_level, tolerance, ctx)?);
    }
    let correction = conformalized_quantile_correction(&lower, &upper, outcomes, alpha, ctx)?;
    Ok(LawConformal {
        variant: LawConformalVariant::ConformalizedQuantile { lower_level, upper_level, tolerance },
        premise: correction.premise(),
        alpha,
        calibration_count: correction.n(),
        rank: Some(correction.k()),
        width: correction.correction(),
        lower_coverage: CoverageBound::Computed(correction.coverage_lower_bound()),
        coverage_gap: CoverageBound::NotComputed,
    })
}

#[cfg(test)]
mod tests {
    use antecedent_core::execution::CancellationToken;

    use super::*;

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(1)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn rank_hand_values() {
        // n=4, alpha=0.2: 5 * 0.8 = 4 exactly -> k=4, finite.
        let r = conformal_rank(4, 0.2).unwrap();
        assert_eq!((r.k(), r.is_vacuous()), (4, false));
        // n=4, alpha=0.1: 5 * 0.9 = 4.5 -> k=5 > 4, vacuous; ceil(1/0.1) - 1 = 9.
        let r = conformal_rank(4, 0.1).unwrap();
        assert_eq!((r.k(), r.is_vacuous(), r.minimum_calibration_size()), (5, true, 9));
        // n=9, alpha=0.1: 10 * 0.9 = 9 mathematically -> k=9 (a plain ceil of the double product
        // can give 10).
        let r = conformal_rank(9, 0.1).unwrap();
        assert_eq!((r.k(), r.is_vacuous()), (9, false));
        // n=19, alpha=0.05: 20 * 0.95 = 19 -> k=19.
        let r = conformal_rank(19, 0.05).unwrap();
        assert_eq!((r.k(), r.is_vacuous()), (19, false));
        // n=8, alpha=0.1: 9 * 0.9 = 8.1 -> k=9 > 8, vacuous at the minimum size 9.
        let r = conformal_rank(8, 0.1).unwrap();
        assert_eq!((r.k(), r.is_vacuous(), r.minimum_calibration_size()), (9, true, 9));
        // n=0 is vacuous with k=1.
        let r = conformal_rank(0, 0.5).unwrap();
        assert_eq!((r.k(), r.is_vacuous()), (1, true));
    }

    #[test]
    fn rank_is_finite_exactly_from_the_minimum_size() {
        for alpha in [0.1, 0.05, 0.2, 0.25, 0.3, 0.01] {
            let m = conformal_rank(1, alpha).unwrap().minimum_calibration_size();
            assert!(!conformal_rank(m, alpha).unwrap().is_vacuous(), "alpha {alpha} n {m}");
            assert!(conformal_rank(m - 1, alpha).unwrap().is_vacuous(), "alpha {alpha}");
        }
    }

    #[test]
    fn lower_bound_only_matches_the_full_split_bits_and_errors() {
        for scores in
            [&[][..], &[0.0, -0.0, 1.0, 1.0], &[1e-300, 5.0, f64::MAX], &[-1.0], &[f64::NAN]]
        {
            for alpha in [0.0, 0.1, 0.2, 0.5, 0.95, 1.0] {
                let full = split_conformal(scores, alpha, &ctx())
                    .map(|s| (*s.rank(), s.half_width().to_bits()));
                let lower = split_rank_and_width(scores, alpha, &ctx())
                    .map(|(rank, width)| (rank, width.to_bits()));
                assert_eq!(lower, full);
            }
        }
    }

    #[test]
    fn split_hand_values_and_permutation_invariance() {
        // Scores {1,3,2,4}, alpha=0.2: k=4 -> 4; distinct, so the upper bound 0.8 + 1/5 = 1.
        let s = split_conformal(&[1.0, 3.0, 2.0, 4.0], 0.2, &ctx()).unwrap();
        assert!(close(s.half_width(), 4.0));
        assert_eq!((s.k(), s.n(), s.is_vacuous(), s.all_distinct()), (4, 4, false, true));
        assert!(close(s.coverage_lower_bound(), 0.8));
        assert_eq!(s.coverage_upper_bound().value().map(|v| close(v, 1.0)), Some(true));
        assert_eq!(s.premise(), ConformalPremise::ExchangeableFixedPredictor);
        // Four equal scores 2, alpha=0.5: k = ceil(5 * 0.5) = 3 -> 2, not distinct, no upper bound.
        let t = split_conformal(&[2.0; 4], 0.5, &ctx()).unwrap();
        assert!(close(t.half_width(), 2.0));
        assert_eq!((t.k(), t.all_distinct()), (3, false));
        assert_eq!(t.coverage_upper_bound(), CoverageBound::NotComputed);
        // Permutation invariance.
        let p = split_conformal(&[4.0, 1.0, 2.0, 3.0], 0.2, &ctx()).unwrap();
        assert_eq!(p.half_width().to_bits(), s.half_width().to_bits());
        // Vacuous: n=4, alpha=0.1.
        let v = split_conformal(&[1.0, 2.0, 3.0, 4.0], 0.1, &ctx()).unwrap();
        assert!(v.is_vacuous() && v.half_width().is_infinite());
        assert_eq!(v.rank().minimum_calibration_size(), 9);
        assert_eq!(v.coverage_upper_bound(), CoverageBound::NotComputed);
        assert_eq!(v.interval_around(5.0), (f64::NEG_INFINITY, f64::INFINITY));
        assert_eq!(s.interval_around(5.0), (1.0, 9.0));
    }

    #[test]
    fn cqr_hand_values() {
        // q_lo=0, q_hi=1, y={-1, 0.5, 3}: scores {max(1,-2)=1, max(-0.5,-0.5)=-0.5, max(-3,2)=2};
        // alpha=0.5, n=3: k = ceil(4 * 0.5) = 2 -> sorted {-0.5, 1, 2}[1] = 1.
        let c =
            conformalized_quantile_correction(&[0.0; 3], &[1.0; 3], &[-1.0, 0.5, 3.0], 0.5, &ctx())
                .unwrap();
        assert!(close(c.correction(), 1.0));
        assert_eq!(c.k(), 2);
        let b = c.interval(0.0, 1.0).unwrap();
        assert!(close(b.lower(), -1.0) && close(b.upper(), 2.0) && !b.crossed());
        // Negative correction: y={0.4, 0.5, 0.6}: scores {-0.4, -0.5, -0.4}; k=2 of sorted
        // {-0.5, -0.4, -0.4} -> -0.4, interval [0.4, 0.6].
        let n =
            conformalized_quantile_correction(&[0.0; 3], &[1.0; 3], &[0.4, 0.5, 0.6], 0.5, &ctx())
                .unwrap();
        assert!(close(n.correction(), -0.4));
        let b = n.interval(0.0, 1.0).unwrap();
        assert!(close(b.lower(), 0.4) && close(b.upper(), 0.6) && !b.crossed());
        // Crossing: the same Q on a band [0.4, 0.6] gives lower 0.8 > upper 0.2, reported as
        // computed and flagged.
        let b = n.interval(0.4, 0.6).unwrap();
        assert!(close(b.lower(), 0.8) && close(b.upper(), 0.2) && b.crossed());
        // A vacuous correction is the whole line, not crossed.
        let v = conformalized_quantile_correction(&[0.0], &[1.0], &[0.5], 0.1, &ctx()).unwrap();
        let b = v.interval(0.0, 1.0).unwrap();
        assert!(v.is_vacuous() && b.lower().is_infinite() && b.lower() < 0.0 && !b.crossed());
    }

    #[test]
    fn cqr_refuses_a_crossed_calibration_row() {
        let err = conformalized_quantile_correction(
            &[0.0, 2.0, 0.0],
            &[1.0, 1.0, 1.0],
            &[0.5; 3],
            0.5,
            &ctx(),
        )
        .unwrap_err();
        assert_eq!(err, ConformalError::CrossedQuantiles { index: 1 });
    }

    #[test]
    fn weighted_hand_values() {
        let scores = [1.0, 2.0, 3.0];
        let weights = [1.0, 1.0, 2.0];
        // Sum w = 4, so masses are 0.2, 0.2, 0.4 and 0.2 at infinity. Level 0.8 (alpha 0.2):
        // cumulative 0.2, 0.4, 0.8 reaches 0.8 at the third score -> 3.
        let w = weighted_conformal(&scores, &weights, None, 0.2, &ctx()).unwrap();
        assert!(close(w.half_width(), 3.0) && !w.is_vacuous());
        assert_eq!(w.coverage_lower_bound(), CoverageBound::NotComputed);
        assert_eq!(w.premise(), ConformalPremise::DeclaredWeights { distances_declared: false });
        assert_eq!(
            w.premise().statement(),
            "the weights are fixed before the calibration outcomes are seen and the test point \
             has weight one: the rows are not assumed exchangeable, and no total-variation \
             distances were declared, so the coverage gap is not computed"
        );
        // Level 0.9 (alpha 0.1): the finite masses total 0.8 < 0.9 -> infinite.
        let w = weighted_conformal(&scores, &weights, None, 0.1, &ctx()).unwrap();
        assert!(w.is_vacuous());
        // d = (0.1, 0, 0.05): gap = (1*0.1 + 1*0 + 2*0.05) / 5 = 0.04; bound 0.8 - 0.04 = 0.76.
        let d = [0.1, 0.0, 0.05];
        let w = weighted_conformal(&scores, &weights, Some(&d), 0.2, &ctx()).unwrap();
        assert!(close(w.coverage_lower_bound().value().unwrap(), 0.76));
        assert!(close(w.coverage_gap().value().unwrap(), 0.04));
        assert_eq!(w.premise(), ConformalPremise::DeclaredWeights { distances_declared: true });
        assert_eq!(
            w.premise().statement(),
            "the weights are fixed before the calibration outcomes are seen and the test point \
             has weight one: the rows are not assumed exchangeable, and coverage holds up to the \
             gap sum(w_i d_i) / (sum(w) + 1), where each d_i in [0, 1] is the total variation of \
             that calibration row's law from the test law"
        );
        // With every weight exactly 1 the masses are 1 / (n + 1), so the answer is split's.
        let scores = [5.0, 1.0, 4.0, 2.0, 3.0, 9.0, 7.0];
        for alpha in [0.2, 0.3, 0.5, 0.05] {
            let w = weighted_conformal(&scores, &[1.0; 7], None, alpha, &ctx()).unwrap();
            let s = split_conformal(&scores, alpha, &ctx()).unwrap();
            assert_eq!(w.half_width().to_bits(), s.half_width().to_bits(), "alpha {alpha}");
        }
        // Ties: ordered by (score, index); three equal scores, alpha 0.5 -> target 2 -> score 2.
        let w = weighted_conformal(&[2.0; 3], &[1.0; 3], None, 0.5, &ctx()).unwrap();
        assert!(close(w.half_width(), 2.0));
    }

    #[test]
    fn weighted_zero_weight_rows_carry_no_mass() {
        // The zero-weight row with the smallest score is skipped: weights (0,1,1), W=2, alpha 0.5
        // -> target 1.5, cumulative 0, 1, 2 reaches it at the third score.
        let w = weighted_conformal(&[0.0, 5.0, 6.0], &[0.0, 1.0, 1.0], None, 0.5, &ctx()).unwrap();
        assert!(close(w.half_width(), 6.0));
    }

    #[test]
    fn weight_constructors() {
        let g = geometric_weights(3, 0.5).unwrap();
        assert!(close(g[0], 0.25) && close(g[1], 0.5) && close(g[2], 1.0));
        let w = window_weights(5, 2).unwrap();
        assert_eq!(w, vec![0.0, 0.0, 0.0, 1.0, 1.0]);
        assert_eq!(window_weights(2, 5).unwrap(), vec![1.0, 1.0]);
    }

    #[test]
    fn aci_recursion_hand_values() {
        // alpha=0.1, gamma=0.1, alpha_1=0.1: a miss gives 0.1 + 0.1 * (0.1 - 1) = 0.01; then a
        // hit gives 0.01 + 0.1 * 0.1 = 0.02. A hit from the start gives 0.1 + 0.01 = 0.11.
        let mut s = AdaptiveConformalState::new(0.1, 0.1).unwrap();
        s.update(false);
        assert!(close(s.alpha_t(), 0.01));
        s.update(true);
        assert!(close(s.alpha_t(), 0.02));
        assert_eq!((s.count(), s.errors()), (2, 1));
        let mut h = AdaptiveConformalState::new(0.1, 0.1).unwrap();
        h.update(true);
        assert!(close(h.alpha_t(), 0.11));
        // alpha_t <= 0 is the infinite state: 0.1 -> 0.01 -> -0.08.
        let mut m = AdaptiveConformalState::new(0.1, 0.1).unwrap();
        assert!(matches!(m.interval_level(), AdaptiveLevel::Level(a) if close(a, 0.1)));
        m.update(false);
        m.update(false);
        assert_eq!(m.interval_level(), AdaptiveLevel::Infinite);
        // alpha_t >= 1 is the empty state: 0.9 + 0.5 * 0.5 = 1.15.
        let mut e = AdaptiveConformalState::with_initial_alpha(0.5, 0.5, 0.9).unwrap();
        e.update(true);
        assert_eq!(e.interval_level(), AdaptiveLevel::Empty);
    }

    #[test]
    fn aci_long_run_bound_hand_case() {
        // alpha_1=0.5, gamma=0.05, T=40: (0.5 + 0.05) / (0.05 * 40) = 0.275.
        let mut s = AdaptiveConformalState::with_initial_alpha(0.3, 0.05, 0.5).unwrap();
        assert_eq!(s.long_run_bound(), None);
        for _ in 0..40 {
            s.update(true);
        }
        assert!(close(s.long_run_bound().unwrap(), 0.275));
        // alpha_1=0.1: max(0.1, 0.9) = 0.9.
        let mut t = AdaptiveConformalState::new(0.1, 0.1).unwrap();
        for _ in 0..100 {
            t.update(true);
        }
        assert!(close(t.long_run_bound().unwrap(), 0.1));
    }

    #[test]
    fn aci_realised_frequency_is_within_the_bound() {
        // Error sequences consistent with the recursion: a hit is forced while alpha_t <= 0 and
        // a miss while alpha_t >= 1. "Always miss" and a period-7 miss pattern both qualify.
        for period in [1_usize, 2, 7] {
            let mut s = AdaptiveConformalState::new(0.1, 0.05).unwrap();
            for t in 0..400 {
                let want_miss = t % period == 0;
                let miss = match s.interval_level() {
                    AdaptiveLevel::Infinite => false,
                    AdaptiveLevel::Empty => true,
                    AdaptiveLevel::Level(_) => want_miss,
                };
                s.update(!miss);
            }
            let gap = (s.error_frequency().unwrap() - 0.1).abs();
            assert!(gap <= s.long_run_bound().unwrap(), "period {period}: gap {gap}");
        }
    }

    #[test]
    fn aci_batch_driver_hand_values() {
        // Predictions 0, outcomes 1..5 (residuals 1..5), alpha=0.3, gamma=1e-9 (alpha_t stays
        // ~0.3), window 3. Rank at m rows is ceil((m+1) * 0.7): m=0 -> 1, 1 -> 2, 2 -> 3 (all
        // > m, infinite); m=3 -> ceil(2.8) = 3.
        // t0-t2: infinite, covered. t3: window {1,2,3} -> 3, residual 4 > 3 miss.
        // t4: window {2,3,4} -> 4, residual 5 > 4 miss.
        let state = AdaptiveConformalState::new(0.3, 1e-9).unwrap();
        let run = adaptive_conformal_run(&[0.0; 5], &[1.0, 2.0, 3.0, 4.0, 5.0], 3, state, &ctx())
            .unwrap();
        assert_eq!(
            run.widths(),
            &[
                AdaptiveWidth::Infinite,
                AdaptiveWidth::Infinite,
                AdaptiveWidth::Infinite,
                AdaptiveWidth::Finite(3.0),
                AdaptiveWidth::Finite(4.0),
            ]
        );
        assert_eq!(run.covered(), &[true, true, true, false, false]);
        let f = run.final_state();
        assert_eq!((f.count(), f.errors()), (5, 2));
        // alpha_t = 0.3 + 1e-9 * (3 * 0.3 + 2 * (0.3 - 1)) = 0.3 - 0.5e-9.
        assert!((f.alpha_t() - (0.3 - 0.5e-9)).abs() < 1e-13);
        assert_eq!(run.window(), 3);
    }

    #[test]
    fn aci_batch_driver_empty_interval_misses() {
        // alpha_1 = 0.9 with gamma 0.5 and a hit pushes alpha_t to 1.15: the next interval is
        // empty and misses. Step 0 is infinite (empty window) and covered.
        let state = AdaptiveConformalState::with_initial_alpha(0.5, 0.5, 0.9).unwrap();
        let run = adaptive_conformal_run(&[0.0, 0.0], &[1.0, 1.0], 2, state, &ctx()).unwrap();
        assert_eq!(run.widths(), &[AdaptiveWidth::Infinite, AdaptiveWidth::Empty]);
        assert_eq!(run.covered(), &[true, false]);
    }

    #[test]
    fn every_error_fires() {
        let c = ctx();
        assert_eq!(
            split_conformal(&[], 0.1, &c).unwrap_err(),
            ConformalError::EmptyCalibration { what: "calibration scores" }
        );
        assert_eq!(
            split_conformal(&[1.0, f64::NAN], 0.1, &c).unwrap_err(),
            ConformalError::NonFinite { what: "calibration score", index: 1 }
        );
        assert_eq!(
            split_conformal(&[1.0, -2.0], 0.1, &c).unwrap_err(),
            ConformalError::Negative { what: "calibration score", index: 1 }
        );
        for alpha in [0.0, 1.0, -0.1, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                split_conformal(&[1.0], alpha, &c),
                Err(ConformalError::AlphaOutOfRange { .. })
            ));
            assert!(matches!(
                conformal_rank(3, alpha),
                Err(ConformalError::AlphaOutOfRange { .. })
            ));
        }
        for gamma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                AdaptiveConformalState::new(0.1, gamma),
                Err(ConformalError::GammaOutOfRange { .. })
            ));
        }
        assert!(matches!(geometric_weights(3, 0.0), Err(ConformalError::RhoOutOfRange { .. })));
        assert!(matches!(geometric_weights(3, 1.5), Err(ConformalError::RhoOutOfRange { .. })));
        assert_eq!(window_weights(3, 0).unwrap_err(), ConformalError::ZeroWindow);
        assert_eq!(
            conformalized_quantile_correction(&[0.0], &[1.0, 2.0], &[0.5], 0.1, &c).unwrap_err(),
            ConformalError::LengthMismatch { what: "upper quantiles", expected: 1, found: 2 }
        );
        assert_eq!(
            conformalized_quantile_correction(&[], &[], &[], 0.1, &c).unwrap_err(),
            ConformalError::EmptyCalibration { what: "calibration rows" }
        );
        assert_eq!(
            conformalized_quantile_correction(&[0.0], &[1.0], &[f64::INFINITY], 0.1, &c)
                .unwrap_err(),
            ConformalError::NonFinite { what: "outcome", index: 0 }
        );
        assert_eq!(
            weighted_conformal(&[1.0, 2.0], &[1.0], None, 0.1, &c).unwrap_err(),
            ConformalError::LengthMismatch { what: "weights", expected: 2, found: 1 }
        );
        assert_eq!(
            weighted_conformal(&[1.0, 2.0], &[1.0, 1.0], Some(&[0.1]), 0.1, &c).unwrap_err(),
            ConformalError::LengthMismatch { what: "distances", expected: 2, found: 1 }
        );
        assert_eq!(
            weighted_conformal(&[1.0, 2.0], &[1.0, -1.0], None, 0.1, &c).unwrap_err(),
            ConformalError::Negative { what: "weight", index: 1 }
        );
        assert_eq!(
            weighted_conformal(&[1.0, 2.0], &[f64::NAN, 1.0], None, 0.1, &c).unwrap_err(),
            ConformalError::NonFinite { what: "weight", index: 0 }
        );
        assert_eq!(
            weighted_conformal(&[1.0, 2.0], &[0.0, 0.0], None, 0.1, &c).unwrap_err(),
            ConformalError::AllWeightsZero
        );
        assert_eq!(
            weighted_conformal(&[1.0, 2.0], &[1.0, 1.0], Some(&[0.1, 1.5]), 0.1, &c).unwrap_err(),
            ConformalError::DistanceOutOfRange { index: 1, value: 1.5 }
        );
        let state = AdaptiveConformalState::new(0.1, 0.1).unwrap();
        assert_eq!(
            adaptive_conformal_run(&[0.0], &[0.0], 0, state, &c).unwrap_err(),
            ConformalError::ZeroWindow
        );
        assert_eq!(
            adaptive_conformal_run(&[0.0, 1.0], &[0.0], 2, state, &c).unwrap_err(),
            ConformalError::LengthMismatch { what: "outcomes", expected: 2, found: 1 }
        );
        assert_eq!(
            adaptive_conformal_run(&[0.0, f64::NAN], &[0.0, 0.0], 2, state, &c).unwrap_err(),
            ConformalError::NonFinite { what: "prediction", index: 1 }
        );
    }

    #[test]
    fn memory_limit_is_enforced_before_allocation() {
        let limited = ExecutionContext::for_tests(1).with_memory_limit(Some(8));
        let err = split_conformal(&[1.0; 100], 0.5, &limited).unwrap_err();
        assert!(matches!(err, ConformalError::ResourceLimit { required_bytes: 800, .. }));
        assert!(matches!(StatsError::from(err), StatsError::ResourceLimit { .. }));
    }

    #[test]
    fn cancellation_stops_the_batch_driver() {
        let state = AdaptiveConformalState::new(0.1, 0.1).unwrap();
        let zeros = vec![0.0; 5000];
        // Already cancelled.
        let cancelled = ctx();
        cancelled.cancellation.cancel();
        assert_eq!(
            adaptive_conformal_run(&zeros, &zeros, 10, state, &cancelled).unwrap_err(),
            ConformalError::Cancelled
        );
        // Cancelled on the second poll, mid-run (the polls are at steps 0 and 4096 of the
        // validation pass and again of the run).
        let mut mid = ctx();
        mid.cancellation = CancellationToken::cancel_after_checks(1);
        assert_eq!(
            adaptive_conformal_run(&zeros, &zeros, 10, state, &mid).unwrap_err(),
            ConformalError::Cancelled
        );
        assert!(matches!(StatsError::from(ConformalError::Cancelled), StatsError::Cancelled));
    }

    // ---- intervals from result laws ----

    fn normal(mean: f64, variance: f64) -> ResultLaw {
        ResultLaw::Gaussian(
            crate::result_law::GaussianLaw::new(
                vec![mean],
                &[variance],
                crate::result_law::NormalityBasis::DeclaredModelLaw,
            )
            .unwrap(),
        )
    }

    fn normals(means: &[f64]) -> Vec<ResultLaw> {
        means.iter().map(|&m| normal(m, 1.0)).collect()
    }

    // Residuals |y - mean| are |0.5 - 0|, |3 - 1|, |1 - 2|, |2.5 - 3| = 0.5, 2, 1, 0.5. With
    // n = 4 and alpha = 0.2 the rank is ceil(5 * 0.8) = 4, the largest, 2. The test law
    // N(10, 4) has mean 10, so the interval is [8, 12].
    #[test]
    fn absolute_residual_from_laws_uses_the_declared_mean() {
        let laws = normals(&[0.0, 1.0, 2.0, 3.0]);
        let fitted = conformal_from_laws(&laws, &[0.5, 3.0, 1.0, 2.5], 0.2, &ctx()).unwrap();
        assert!(close(fitted.width(), 2.0));
        assert_eq!((fitted.calibration_count(), fitted.rank()), (4, Some(4)));
        assert_eq!(fitted.variant(), LawConformalVariant::AbsoluteResidual);
        let interval = fitted.interval_for(&normal(10.0, 4.0), &ctx()).unwrap();
        assert!(close(interval.lower(), 8.0) && close(interval.upper(), 12.0));
        assert_eq!(interval.premise(), ConformalPremise::ExchangeableFixedPredictor);
        assert_eq!((interval.calibration_count(), interval.rank()), (4, Some(4)));
        assert!(interval.assumption().contains("exchangeable"));
        assert!(close(fitted.coverage_lower_bound().value().unwrap(), 0.8));
    }

    // Moments declare a mean and no quantile: nine residuals of 1 at alpha 0.1 have rank
    // ceil(10 * 0.9) = 9, the largest, so the width is 1; the quantile construction is refused.
    #[test]
    fn a_moments_law_supplies_its_mean_and_not_its_quantile() {
        use crate::result_law::MomentsLaw;
        let moments = |m: f64| ResultLaw::Moments(MomentsLaw::new(vec![m], &[1.0]).unwrap());
        let laws: Vec<ResultLaw> = (0..9).map(|i| moments(f64::from(i))).collect();
        let outcomes: Vec<f64> = (0..9).map(|i| f64::from(i) + 1.0).collect();
        let fitted = conformal_from_laws(&laws, &outcomes, 0.1, &ctx()).unwrap();
        assert!(close(fitted.width(), 1.0));
        assert_eq!(fitted.rank(), Some(9));
        let refused =
            conformalized_quantile_from_laws(&laws, &outcomes, 0.25, 0.75, 1e-6, 0.1, &ctx())
                .unwrap_err();
        assert_eq!(
            refused,
            LawConformalError::UndeclaredOperation {
                index: 0,
                form: LawForm::Moments,
                operation: Operation::Quantile,
            }
        );
    }

    // Retained draws declare no mean: their mean is an empirical statement, so the interval
    // is refused and nothing is estimated from the sample.
    #[test]
    fn a_draw_set_law_is_refused_for_the_mean_and_the_quantile() {
        use crate::result_law::{AlignmentKey, DrawsLaw};
        let draws = ResultLaw::Draws(
            DrawsLaw::new(vec![1.0, 2.0, 3.0], 1, None, AlignmentKey::Unaligned).unwrap(),
        );
        let laws = vec![draws];
        let mean_error = conformal_from_laws(&laws, &[2.0], 0.2, &ctx()).unwrap_err();
        assert_eq!(
            mean_error,
            LawConformalError::UndeclaredOperation {
                index: 0,
                form: LawForm::Draws,
                operation: Operation::Mean,
            }
        );
        let quantile_error =
            conformalized_quantile_from_laws(&laws, &[2.0], 0.25, 0.75, 1e-6, 0.2, &ctx())
                .unwrap_err();
        assert!(matches!(
            quantile_error,
            LawConformalError::UndeclaredOperation { operation: Operation::Quantile, .. }
        ));
    }

    // The standard normal quantile at 0.75 is z = 0.6744897501960817. With means 0 and outcomes
    // 0.1, -2, 1, 0.5 the score max(q_lo - y, y - q_hi) is |y| - z. Rank 4 of 4 at alpha 0.2 is
    // the largest, 2 - z, so on a test law N(5, 1) the interval is
    // [5 - z - (2 - z), 5 + z + (2 - z)] = [3, 7].
    #[test]
    fn conformalized_quantile_from_laws_uses_the_declared_quantiles() {
        let laws = normals(&[0.0; 4]);
        let fitted = conformalized_quantile_from_laws(
            &laws,
            &[0.1, -2.0, 1.0, 0.5],
            0.25,
            0.75,
            1e-6,
            0.2,
            &ctx(),
        )
        .unwrap();
        let z = 0.674_489_750_196_081_7;
        assert!((fitted.width() - (2.0 - z)).abs() < 1e-6);
        assert_eq!((fitted.calibration_count(), fitted.rank()), (4, Some(4)));
        let interval = fitted.interval_for(&normal(5.0, 1.0), &ctx()).unwrap();
        assert!((interval.lower() - 3.0).abs() < 1e-6 && (interval.upper() - 7.0).abs() < 1e-6);
        assert!(!interval.crossed());
        assert_eq!(interval.premise(), ConformalPremise::ExchangeableFixedPredictor);
    }

    // Equal weights make the weighted construction the split one: width 2, no integer rank.
    // Declared distances 0.1 on four rows of weight 1 give the gap 0.4 / (4 + 1) = 0.08 and
    // the lower bound 0.8 - 0.08 = 0.72.
    #[test]
    fn weighted_from_laws_states_its_premise_and_gap() {
        let laws = normals(&[0.0, 1.0, 2.0, 3.0]);
        let outcomes = [0.5, 3.0, 1.0, 2.5];
        let weights = [1.0; 4];
        let fitted =
            weighted_conformal_from_laws(&laws, &outcomes, &weights, Some(&[0.1; 4]), 0.2, &ctx())
                .unwrap();
        assert!(close(fitted.width(), 2.0));
        assert_eq!((fitted.calibration_count(), fitted.rank()), (4, None));
        assert!(close(fitted.coverage_gap().value().unwrap(), 0.08));
        assert!(close(fitted.coverage_lower_bound().value().unwrap(), 0.72));
        assert_eq!(
            fitted.premise(),
            ConformalPremise::DeclaredWeights { distances_declared: true }
        );
        let bare =
            weighted_conformal_from_laws(&laws, &outcomes, &weights, None, 0.2, &ctx()).unwrap();
        assert_eq!(bare.coverage_gap(), CoverageBound::NotComputed);
        assert_eq!(
            bare.interval_for(&normal(0.0, 1.0), &ctx()).unwrap().premise(),
            ConformalPremise::DeclaredWeights { distances_declared: false }
        );
    }

    // One calibration row at alpha 0.2 has rank ceil(2 * 0.8) = 2 > 1: the whole line.
    #[test]
    fn a_vacuous_rank_gives_the_whole_line() {
        let fitted = conformal_from_laws(&normals(&[0.0]), &[1.0], 0.2, &ctx()).unwrap();
        assert!(fitted.is_vacuous());
        let interval = fitted.interval_for(&normal(3.0, 1.0), &ctx()).unwrap();
        assert_eq!((interval.lower(), interval.upper()), (f64::NEG_INFINITY, f64::INFINITY));
    }

    #[test]
    fn law_inputs_are_validated() {
        let laws = normals(&[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(
            conformal_from_laws(&laws, &[0.0; 3], 0.2, &ctx()).unwrap_err(),
            LawConformalError::Conformal(ConformalError::LengthMismatch {
                what: "outcomes",
                expected: 4,
                found: 3,
            })
        );
        assert!(matches!(
            conformalized_quantile_from_laws(&laws, &[0.0; 4], 0.8, 0.2, 1e-6, 0.2, &ctx()),
            Err(LawConformalError::InvalidLevels { .. })
        ));
        let wide = ResultLaw::Gaussian(
            crate::result_law::GaussianLaw::new(
                vec![0.0, 0.0],
                &[1.0, 0.0, 0.0, 1.0],
                crate::result_law::NormalityBasis::DeclaredModelLaw,
            )
            .unwrap(),
        );
        assert_eq!(
            conformal_from_laws(&[wide], &[0.0], 0.2, &ctx()).unwrap_err(),
            LawConformalError::NotScalar { index: 0, dimension: 2 }
        );
        assert!(matches!(
            conformal_from_laws(&laws, &[0.0, 0.0, 0.0, f64::NAN], 0.2, &ctx()),
            Err(LawConformalError::Conformal(ConformalError::NonFinite { index: 3, .. }))
        ));
    }
}
