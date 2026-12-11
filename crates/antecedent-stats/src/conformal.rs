//! Conformal interval kernels over slices.
//!
//! Every function here takes plain slices of scores, predictions or outcomes and returns the
//! half-width (or correction) together with the finite-sample rank it came from, the premise the
//! guarantee rests on and the coverage bounds that premise supports. There is no model or law
//! type: the caller computes the conformity scores.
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
//! * The weighted interval covers at least `1 - alpha - sum(w_i d_i) / (sum(w) + 1)` for the
//!   declared weights `w_i` and declared total-variation distances `d_i`. Without declared
//!   distances no bound is computed.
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
    /// Rows are not exchangeable; the guarantee is up to a gap bounded by declared weights.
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
    if index % CANCEL_STRIDE == 0 && ctx.cancellation.is_cancelled() {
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

/// The `k`-th smallest of `work` (`+infinity` when `k > n`) and whether all values differ.
fn order_statistic(mut work: Vec<f64>, alpha: f64) -> OrderStatistic {
    let rank = rank_for(work.len(), alpha);
    let value = if rank.is_vacuous() {
        f64::INFINITY
    } else {
        let (_, kth, _) = work.select_nth_unstable_by(rank.k() - 1, f64::total_cmp);
        *kth
    };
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
    validate_alpha(alpha)?;
    if scores.is_empty() {
        return Err(ConformalError::EmptyCalibration { what: "calibration scores" });
    }
    let _lease = admit(ctx, bytes_of(scores.len(), size_of::<f64>()))?;
    let work = checked_copy(ctx, scores, "calibration score", true)?;
    let OrderStatistic { rank, value, distinct } = order_statistic(work, alpha);
    let (lower_coverage, upper_coverage) = exchangeable_bounds(&rank, distinct);
    Ok(SplitConformal { half_width: value, rank, distinct, lower_coverage, upper_coverage })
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
/// [`split_conformal`] on the same scores. With declared `distances` (total-variation distances
/// in [0, 1]) the coverage lower bound is reported; without them it is not computed.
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
    if let Some(distances) = distances {
        if distances.len() != n {
            return Err(ConformalError::LengthMismatch {
                what: "distances",
                expected: n,
                found: distances.len(),
            });
        }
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
        if arrival.len() == window {
            if let Some(oldest) = arrival.pop_front() {
                if let Ok(position) = sorted.binary_search_by(|value| value.total_cmp(&oldest)) {
                    sorted.remove(position);
                }
            }
        }
        let position = sorted.partition_point(|value| value.total_cmp(&residual).is_lt());
        sorted.insert(position, residual);
        arrival.push_back(residual);
    }
    Ok(AdaptiveRun { widths, covered, final_state: state, window })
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
        // Level 0.9 (alpha 0.1): the finite masses total 0.8 < 0.9 -> infinite.
        let w = weighted_conformal(&scores, &weights, None, 0.1, &ctx()).unwrap();
        assert!(w.is_vacuous());
        // d = (0.1, 0, 0.05): gap = (1*0.1 + 1*0 + 2*0.05) / 5 = 0.04; bound 0.8 - 0.04 = 0.76.
        let d = [0.1, 0.0, 0.05];
        let w = weighted_conformal(&scores, &weights, Some(&d), 0.2, &ctx()).unwrap();
        assert!(close(w.coverage_lower_bound().value().unwrap(), 0.76));
        assert!(close(w.coverage_gap().value().unwrap(), 0.04));
        assert_eq!(w.premise(), ConformalPremise::DeclaredWeights { distances_declared: true });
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
}
