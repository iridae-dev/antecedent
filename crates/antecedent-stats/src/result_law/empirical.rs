//! Empirical statements: what retained draws support, each with its Monte Carlo error bound.
//!
//! A statement here is computed from a sample and is labelled empirical wherever it is
//! published. None of these types converts into a CDF, quantile or density value, and a consumer
//! that requires a declared CDF, quantile or density never accepts one.
//!
//! The bounds and their premises:
//!
//! * A tail probability carries the Clopper-Pearson interval. For independent equally weighted
//!   draws the count is `Binomial(N, p)`, so the interval is exact and finite-sample. With
//!   weights, or with a caller-supplied effective sample size, the count is replaced by the
//!   effective size and the interval is the same beta-quantile construction at a fractional
//!   count: it is labelled asymptotic.
//! * A quantile carries a distribution-free bracket of order statistics. With `B` the number of
//!   draws below the true `p` quantile, `B ~ Binomial(N, p)` for independent draws of a
//!   continuous law, and `[x_(l), x_(u)]` covers the quantile with probability
//!   `P(l <= B <= u - 1)`. The ranks are the widest pair with each tail at most half the
//!   miscoverage level. With weights or a supplied effective size `n` (rounded down) the same
//!   ranks are mapped through the weighted empirical quantile function at levels `l / n` and
//!   `u / n`, and the bracket is labelled asymptotic.
//! * A mean carries its Monte Carlo standard error.
//!
//! The binomial tails are evaluated through the regularised incomplete beta function
//! (`P(B <= j) = I_{1-p}(N - j, j + 1)` and `P(B >= j) = I_p(j, N - j + 1)`), which are the exact
//! binomial tails to the accuracy of that function. The rank search requires each tail to be at
//! most `(1 - RANK_MARGIN)` times its allowance, so a rank is never chosen by rounding alone.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_core::execution::AdmissionLease;

use super::draws::DrawsLaw;
use super::error::{
    CANCEL_STRIDE, LawForm, Operation, ResultLawError, admit_cells, check_cancel, domain, invalid,
    shape,
};
use super::support::{LinearFunctional, check_open_probability};
use crate::binomial_interval::clopper_pearson;
use crate::special::{beta_quantile, regularized_incomplete_beta};

/// Relative margin kept between a computed binomial tail and its allowance when ranks are chosen.
pub const RANK_MARGIN: f64 = 1e-9;

/// The largest sample size searched for the smallest size that brackets a quantile.
const MAXIMUM_SEARCHED_SIZE: u64 = 1 << 53;

/// Whether a bound holds in finite samples or in the large-sample limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum BoundBasis {
    /// Exact for independent equally weighted draws.
    FiniteSample,
    /// Holds as the effective sample size grows: weighted draws, or a caller-supplied effective
    /// sample size for dependent draws.
    Asymptotic,
}

impl BoundBasis {
    /// Stable `snake_case` label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FiniteSample => "finite_sample",
            Self::Asymptotic => "asymptotic",
        }
    }
}

/// The confidence of an empirical bound and, for dependent draws, the effective sample size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmpiricalSettings {
    confidence: f64,
    effective_sample_size: Option<f64>,
}

impl EmpiricalSettings {
    /// Bounds at `confidence` strictly inside `(0, 1)`, with the sample size taken from the
    /// draws: their count, or the Kish effective size of their weights.
    ///
    /// # Errors
    /// [`ResultLawError::Invalid`] for a confidence outside `(0, 1)`.
    pub fn new(confidence: f64) -> Result<Self, ResultLawError> {
        if confidence.is_finite() && confidence > 0.0 && confidence < 1.0 {
            Ok(Self { confidence, effective_sample_size: None })
        } else {
            Err(invalid(LawForm::Draws, "the confidence must lie strictly between 0 and 1"))
        }
    }

    /// The same settings with an effective sample size declared by the caller, as for an
    /// autocorrelated chain. It replaces the count (and any weights' Kish size) in every bound
    /// and relabels the bounds asymptotic.
    ///
    /// # Errors
    /// [`ResultLawError::Invalid`] for a size that is not positive and finite.
    pub fn with_effective_sample_size(mut self, size: f64) -> Result<Self, ResultLawError> {
        if size.is_finite() && size > 0.0 {
            self.effective_sample_size = Some(size);
            Ok(self)
        } else {
            Err(invalid(LawForm::Draws, "the effective sample size must be positive and finite"))
        }
    }

    /// The confidence level.
    #[must_use]
    pub const fn confidence(&self) -> f64 {
        self.confidence
    }

    /// The declared effective sample size, if any.
    #[must_use]
    pub const fn effective_sample_size(&self) -> Option<f64> {
        self.effective_sample_size
    }
}

/// Which side of the threshold a tail probability is the mass of.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum TailKind {
    /// `P(f(x) <= t)`.
    AtMost,
    /// `P(f(x) > t)`.
    Exceeds,
}

/// An empirical tail probability with its exact binomial interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TailProbability {
    kind: TailKind,
    threshold: f64,
    estimate: f64,
    lower: f64,
    upper: f64,
    confidence: f64,
    effective_sample_size: f64,
    basis: BoundBasis,
}

impl TailProbability {
    /// Which tail.
    #[must_use]
    pub const fn kind(&self) -> TailKind {
        self.kind
    }

    /// The threshold `t`.
    #[must_use]
    pub const fn threshold(&self) -> f64 {
        self.threshold
    }

    /// The weighted fraction of draws on the tail's side of the threshold.
    #[must_use]
    pub const fn estimate(&self) -> f64 {
        self.estimate
    }

    /// The lower end of the interval.
    #[must_use]
    pub const fn lower(&self) -> f64 {
        self.lower
    }

    /// The upper end of the interval.
    #[must_use]
    pub const fn upper(&self) -> f64 {
        self.upper
    }

    /// The confidence of the interval.
    #[must_use]
    pub const fn confidence(&self) -> f64 {
        self.confidence
    }

    /// The effective sample size the interval was computed with.
    #[must_use]
    pub const fn effective_sample_size(&self) -> f64 {
        self.effective_sample_size
    }

    /// Whether the interval is finite-sample or asymptotic.
    #[must_use]
    pub const fn basis(&self) -> BoundBasis {
        self.basis
    }

    /// The complementary tail, with the interval reflected.
    #[must_use]
    pub fn complement(self) -> Self {
        Self {
            kind: match self.kind {
                TailKind::AtMost => TailKind::Exceeds,
                TailKind::Exceeds => TailKind::AtMost,
            },
            estimate: 1.0 - self.estimate,
            lower: 1.0 - self.upper,
            upper: 1.0 - self.lower,
            ..self
        }
    }
}

/// An empirical quantile with its distribution-free order-statistic bracket.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantileBracket {
    level: f64,
    point: f64,
    lower: f64,
    upper: f64,
    lower_rank: u64,
    upper_rank: u64,
    rank_sample_size: u64,
    confidence: f64,
    effective_sample_size: f64,
    basis: BoundBasis,
}

impl QuantileBracket {
    /// The quantile level `p`.
    #[must_use]
    pub const fn level(&self) -> f64 {
        self.level
    }

    /// The point order statistic: the weighted empirical quantile at `p`.
    #[must_use]
    pub const fn point(&self) -> f64 {
        self.point
    }

    /// The lower end of the bracket, the order statistic of rank [`Self::lower_rank`].
    #[must_use]
    pub const fn lower(&self) -> f64 {
        self.lower
    }

    /// The upper end of the bracket, the order statistic of rank [`Self::upper_rank`].
    #[must_use]
    pub const fn upper(&self) -> f64 {
        self.upper
    }

    /// The lower rank `l`.
    #[must_use]
    pub const fn lower_rank(&self) -> u64 {
        self.lower_rank
    }

    /// The upper rank `u`.
    #[must_use]
    pub const fn upper_rank(&self) -> u64 {
        self.upper_rank
    }

    /// The sample size the ranks were derived for: the draw count, or the effective size rounded
    /// down.
    #[must_use]
    pub const fn rank_sample_size(&self) -> u64 {
        self.rank_sample_size
    }

    /// The confidence the bracket was built for.
    #[must_use]
    pub const fn confidence(&self) -> f64 {
        self.confidence
    }

    /// The effective sample size used.
    #[must_use]
    pub const fn effective_sample_size(&self) -> f64 {
        self.effective_sample_size
    }

    /// Whether the bracket is finite-sample or asymptotic.
    #[must_use]
    pub const fn basis(&self) -> BoundBasis {
        self.basis
    }
}

/// A quantile the sample is too small to bracket at the requested confidence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unbracketed {
    level: f64,
    confidence: f64,
    sample_size: u64,
    minimum_sample_size: u64,
    basis: BoundBasis,
}

impl Unbracketed {
    /// The quantile level `p`.
    #[must_use]
    pub const fn level(&self) -> f64 {
        self.level
    }

    /// The confidence asked for.
    #[must_use]
    pub const fn confidence(&self) -> f64 {
        self.confidence
    }

    /// The sample size available: the draw count, or the effective size rounded down.
    #[must_use]
    pub const fn sample_size(&self) -> u64 {
        self.sample_size
    }

    /// The smallest sample size whose order statistics bracket this quantile at this
    /// confidence.
    #[must_use]
    pub const fn minimum_sample_size(&self) -> u64 {
        self.minimum_sample_size
    }

    /// Whether the size is a count or an effective size.
    #[must_use]
    pub const fn basis(&self) -> BoundBasis {
        self.basis
    }
}

/// The outcome of asking for an empirical quantile: a bracket, or the statement that the sample
/// is too small to give one.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum QuantileStatement {
    /// The bracket and the point order statistic.
    Bracketed(QuantileBracket),
    /// No bracket exists at this size and confidence.
    Unbracketed(Unbracketed),
}

/// An empirical central interval: the brackets of the two tail quantiles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CentralInterval {
    mass: f64,
    lower: QuantileStatement,
    upper: QuantileStatement,
}

impl CentralInterval {
    /// The central mass of the interval.
    #[must_use]
    pub const fn mass(&self) -> f64 {
        self.mass
    }

    /// The statement for the quantile at level `(1 - mass) / 2`.
    #[must_use]
    pub const fn lower(&self) -> &QuantileStatement {
        &self.lower
    }

    /// The statement for the quantile at level `(1 + mass) / 2`.
    #[must_use]
    pub const fn upper(&self) -> &QuantileStatement {
        &self.upper
    }
}

/// An empirical mean with its Monte Carlo standard error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmpiricalMean {
    estimate: f64,
    standard_error: f64,
    effective_sample_size: f64,
    basis: BoundBasis,
}

impl EmpiricalMean {
    /// The weighted mean of the draws.
    #[must_use]
    pub const fn estimate(&self) -> f64 {
        self.estimate
    }

    /// The Monte Carlo standard error of the mean.
    #[must_use]
    pub const fn standard_error(&self) -> f64 {
        self.standard_error
    }

    /// The effective sample size the standard error was computed with.
    #[must_use]
    pub const fn effective_sample_size(&self) -> f64 {
        self.effective_sample_size
    }

    /// Whether the standard error is finite-sample or asymptotic.
    #[must_use]
    pub const fn basis(&self) -> BoundBasis {
        self.basis
    }
}

/// A statement derived from a sample. It is labelled empirical wherever it is published and has
/// no conversion into a declared CDF, quantile or density value.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum EmpiricalStatement {
    /// A tail probability.
    TailProbability(TailProbability),
    /// A quantile bracket, or the statement that none exists.
    Quantile(QuantileStatement),
    /// A central interval.
    CentralInterval(CentralInterval),
    /// A mean.
    Mean(EmpiricalMean),
}

impl EmpiricalStatement {
    /// The label every empirical statement is published under.
    pub const LABEL: &'static str = "empirical";

    /// The label: always [`Self::LABEL`].
    #[must_use]
    pub const fn label(&self) -> &'static str {
        Self::LABEL
    }
}

impl From<TailProbability> for EmpiricalStatement {
    fn from(value: TailProbability) -> Self {
        Self::TailProbability(value)
    }
}

impl From<QuantileStatement> for EmpiricalStatement {
    fn from(value: QuantileStatement) -> Self {
        Self::Quantile(value)
    }
}

impl From<CentralInterval> for EmpiricalStatement {
    fn from(value: CentralInterval) -> Self {
        Self::CentralInterval(value)
    }
}

impl From<EmpiricalMean> for EmpiricalStatement {
    fn from(value: EmpiricalMean) -> Self {
        Self::Mean(value)
    }
}

/// The ranks of a quantile bracket, or the smallest size that would give one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RankOutcome {
    /// Ranks `lower <= upper` in `1..=n`.
    Ranks {
        /// The lower rank.
        lower: u64,
        /// The upper rank.
        upper: u64,
    },
    /// No ranks exist at this size.
    Unbracketed {
        /// The smallest size with ranks.
        minimum_sample_size: u64,
    },
}

/// The ranks `(l, u)` of the widest-tail bracket for `B ~ Binomial(n, p)`, or `None`.
///
/// `l` is the largest rank with `P(B <= l - 1) <= tail` and `u` the smallest with
/// `P(B >= u) <= tail`, so `P(l <= B <= u - 1) >= 1 - 2 tail`.
fn ranks_for(n: u64, p: f64, tail: f64) -> Option<(u64, u64)> {
    if n == 0 {
        return None;
    }
    let allowance = tail * (1.0 - RANK_MARGIN);
    let size = n as f64;
    // P(B <= l - 1) = I_{1-p}(n - l + 1, l)
    let lower_ok =
        |l: u64| regularized_incomplete_beta(1.0 - p, size - l as f64 + 1.0, l as f64) <= allowance;
    // P(B >= u) = I_p(u, n - u + 1)
    let upper_ok =
        |u: u64| regularized_incomplete_beta(p, u as f64, size - u as f64 + 1.0) <= allowance;
    if !lower_ok(1) || !upper_ok(n) {
        return None;
    }
    let (mut low, mut high) = (1_u64, n);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if lower_ok(mid) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    let lower = low;
    let (mut low, mut high) = (1_u64, n);
    while low < high {
        let mid = low + (high - low) / 2;
        if upper_ok(mid) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    Some((lower, low))
}

/// The ranks for `n` draws at quantile level `p` and `confidence`, or the smallest `n` that
/// brackets.
pub(super) fn bracket_ranks(n: u64, p: f64, confidence: f64) -> RankOutcome {
    let tail = 0.5 * (1.0 - confidence);
    if let Some((lower, upper)) = ranks_for(n, p, tail) {
        return RankOutcome::Ranks { lower, upper };
    }
    let mut high = 1_u64;
    while ranks_for(high, p, tail).is_none() {
        if high >= MAXIMUM_SEARCHED_SIZE {
            return RankOutcome::Unbracketed { minimum_sample_size: MAXIMUM_SEARCHED_SIZE };
        }
        high = high.saturating_mul(2);
    }
    let mut low = high / 2;
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if ranks_for(mid, p, tail).is_some() {
            high = mid;
        } else {
            low = mid;
        }
    }
    RankOutcome::Unbracketed { minimum_sample_size: high }
}

/// The two-sided interval `(lower, upper)` for a fractional success count `x` of `n` effective
/// draws: the Clopper-Pearson construction with the beta quantiles taken at real parameters.
fn fractional_clopper_pearson(x: f64, n: f64, confidence: f64) -> (f64, f64) {
    let tail = 0.5 * (1.0 - confidence);
    let lower = if x <= 0.0 { 0.0 } else { beta_quantile(tail, x, n - x + 1.0) };
    let upper = if x >= n { 1.0 } else { beta_quantile(1.0 - tail, x + 1.0, n - x) };
    (lower, upper)
}

/// How many draws a bound is worth, and what that rests on.
struct Sizing {
    /// The size the bound is computed with.
    effective: f64,
    /// The size observations contribute to variance estimation: the count, or the Kish size.
    observed: f64,
    basis: BoundBasis,
}

/// Sorted functional values, each with its running weight, the total weight, and the lease.
type CumulativeWeights = (Vec<(f64, f64)>, f64, AdmissionLease);

impl DrawsLaw {
    fn sizing(&self, settings: &EmpiricalSettings) -> Sizing {
        let observed = self.kish_effective_sample_size();
        match (settings.effective_sample_size, self.weights()) {
            (Some(size), _) => Sizing { effective: size, observed, basis: BoundBasis::Asymptotic },
            (None, Some(_)) => {
                Sizing { effective: observed, observed, basis: BoundBasis::Asymptotic }
            }
            (None, None) => {
                Sizing { effective: observed, observed, basis: BoundBasis::FiniteSample }
            }
        }
    }

    fn weight(&self, row: usize) -> f64 {
        self.weights().map_or(1.0, |w| w[row])
    }

    /// `(value, weight)` of the functional on every draw, with the lease that admitted them.
    fn functional_pairs(
        &self,
        functional: &LinearFunctional,
        ctx: &ExecutionContext,
    ) -> Result<(Vec<(f64, f64)>, AdmissionLease), ResultLawError> {
        let n = self.len();
        let lease = admit_cells(ctx, n, 16, "empirical functional values")?;
        let mut pairs = Vec::with_capacity(n);
        for row in 0..n {
            if row % CANCEL_STRIDE == 0 {
                check_cancel(ctx)?;
            }
            pairs.push((functional.apply(self.row(row)), self.weight(row)));
        }
        Ok((pairs, lease))
    }

    /// The empirical tail probability `P(f(x) <= t)` with its exact binomial interval.
    ///
    /// For independent equally weighted draws and no declared effective size the interval is the
    /// exact Clopper-Pearson interval of the count, labelled finite-sample. Otherwise the count
    /// is the estimate times the effective size, the interval uses the same construction at that
    /// fractional count, and it is labelled asymptotic.
    ///
    /// # Errors
    /// [`ResultLawError::Shape`] for a functional of another dimension or a `NaN` threshold;
    /// cancellation from the context.
    pub fn tail_probability(
        &self,
        functional: &LinearFunctional,
        threshold: f64,
        settings: &EmpiricalSettings,
        ctx: &ExecutionContext,
    ) -> Result<TailProbability, ResultLawError> {
        functional.check_dimension(self.dimension())?;
        if threshold.is_nan() {
            return Err(shape("the threshold is not a number"));
        }
        let sizing = self.sizing(settings);
        let (mut below, mut total, mut count) = (0.0_f64, 0.0_f64, 0_u64);
        for row in 0..self.len() {
            if row % CANCEL_STRIDE == 0 {
                check_cancel(ctx)?;
            }
            let w = self.weight(row);
            total += w;
            if functional.apply(self.row(row)) <= threshold {
                below += w;
                count += 1;
            }
        }
        let estimate = below / total;
        let (lower, upper) = if self.weights().is_none() && settings.effective_sample_size.is_none()
        {
            clopper_pearson(count, self.len() as u64, settings.confidence)
                .ok_or_else(|| invalid(LawForm::Draws, "no interval for this count"))?
        } else {
            fractional_clopper_pearson(
                estimate * sizing.effective,
                sizing.effective,
                settings.confidence,
            )
        };
        Ok(TailProbability {
            kind: TailKind::AtMost,
            threshold,
            estimate,
            lower,
            upper,
            confidence: settings.confidence,
            effective_sample_size: sizing.effective,
            basis: sizing.basis,
        })
    }

    /// The values of a functional sorted ascending, each paired with the running total weight,
    /// and that total.
    fn sorted_cumulative(
        &self,
        functional: &LinearFunctional,
        ctx: &ExecutionContext,
    ) -> Result<CumulativeWeights, ResultLawError> {
        let (mut pairs, lease) = self.functional_pairs(functional, ctx)?;
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut running = 0.0;
        for entry in &mut pairs {
            running += entry.1;
            entry.1 = running;
        }
        Ok((pairs, running, lease))
    }

    fn quantile_from_sorted(
        sorted: &[(f64, f64)],
        total: f64,
        p: f64,
        sizing: &Sizing,
        confidence: f64,
    ) -> Result<QuantileStatement, ResultLawError> {
        // The weighted empirical quantile `inf { x : F(x) >= q }`; for N equal weights the
        // order statistic of rank `N q`.
        let at = |q: f64| -> f64 {
            let index = sorted.partition_point(|&(_, cumulative)| cumulative / total < q);
            sorted[index.min(sorted.len() - 1)].0
        };
        let size = sizing.effective.floor();
        if size < 1.0 {
            return Err(domain(Operation::Quantile, "the effective sample size is below one draw"));
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "size is a finite floor of at least one"
        )]
        let n = size as u64;
        Ok(match bracket_ranks(n, p, confidence) {
            RankOutcome::Ranks { lower, upper } => QuantileStatement::Bracketed(QuantileBracket {
                level: p,
                point: at(p),
                lower: at(lower as f64 / size),
                upper: at(upper as f64 / size),
                lower_rank: lower,
                upper_rank: upper,
                rank_sample_size: n,
                confidence,
                effective_sample_size: sizing.effective,
                basis: sizing.basis,
            }),
            RankOutcome::Unbracketed { minimum_sample_size } => {
                QuantileStatement::Unbracketed(Unbracketed {
                    level: p,
                    confidence,
                    sample_size: n,
                    minimum_sample_size,
                    basis: sizing.basis,
                })
            }
        })
    }

    /// The empirical `p` quantile of a functional with its distribution-free order-statistic
    /// bracket, or the statement that the sample is too small to bracket it.
    ///
    /// # Errors
    /// [`ResultLawError::Domain`] for `p` outside `(0, 1)` or an effective size below one;
    /// shape, admission and cancellation errors as [`Self::tail_probability`].
    pub fn quantile_statement(
        &self,
        functional: &LinearFunctional,
        p: f64,
        settings: &EmpiricalSettings,
        ctx: &ExecutionContext,
    ) -> Result<QuantileStatement, ResultLawError> {
        check_open_probability(Operation::Quantile, p)?;
        functional.check_dimension(self.dimension())?;
        let sizing = self.sizing(settings);
        let (sorted, total, _lease) = self.sorted_cumulative(functional, ctx)?;
        Self::quantile_from_sorted(&sorted, total, p, &sizing, settings.confidence)
    }

    /// The empirical central interval of `mass`: the quantiles at `(1 - mass) / 2` and
    /// `(1 + mass) / 2`, each bracketed at the settings' confidence.
    ///
    /// # Errors
    /// As [`Self::quantile_statement`], with `mass` strictly inside `(0, 1)`.
    pub fn central_interval(
        &self,
        functional: &LinearFunctional,
        mass: f64,
        settings: &EmpiricalSettings,
        ctx: &ExecutionContext,
    ) -> Result<CentralInterval, ResultLawError> {
        check_open_probability(Operation::Quantile, mass)?;
        functional.check_dimension(self.dimension())?;
        let sizing = self.sizing(settings);
        let (sorted, total, _lease) = self.sorted_cumulative(functional, ctx)?;
        let lower = Self::quantile_from_sorted(
            &sorted,
            total,
            0.5 * (1.0 - mass),
            &sizing,
            settings.confidence,
        )?;
        let upper = Self::quantile_from_sorted(
            &sorted,
            total,
            0.5 * (1.0 + mass),
            &sizing,
            settings.confidence,
        )?;
        Ok(CentralInterval { mass, lower, upper })
    }

    /// The weighted mean of a function of each draw with its Monte Carlo standard error
    /// `sqrt(s^2 / n_eff)`, where `s^2` is the weighted sample variance corrected by
    /// `m / (m - 1)` for the observed size `m` (the count, or the Kish size).
    pub(super) fn mean_of_row_function<F: Fn(&[f64]) -> f64>(
        &self,
        function: F,
        settings: &EmpiricalSettings,
        ctx: &ExecutionContext,
    ) -> Result<EmpiricalMean, ResultLawError> {
        let sizing = self.sizing(settings);
        if sizing.observed <= 1.0 {
            return Err(ResultLawError::Undefined {
                form: LawForm::Draws,
                operation: Operation::Mean,
                reason: "a standard error needs an effective size above one",
            });
        }
        let (mut weighted_sum, mut total) = (0.0_f64, 0.0_f64);
        for row in 0..self.len() {
            if row % CANCEL_STRIDE == 0 {
                check_cancel(ctx)?;
            }
            let w = self.weight(row);
            weighted_sum += w * function(self.row(row));
            total += w;
        }
        let mean = weighted_sum / total;
        let mut spread = 0.0_f64;
        for row in 0..self.len() {
            if row % CANCEL_STRIDE == 0 {
                check_cancel(ctx)?;
            }
            let d = function(self.row(row)) - mean;
            spread += self.weight(row) * d * d;
        }
        let variance = spread / total * sizing.observed / (sizing.observed - 1.0);
        Ok(EmpiricalMean {
            estimate: mean,
            standard_error: (variance / sizing.effective).sqrt(),
            effective_sample_size: sizing.effective,
            basis: sizing.basis,
        })
    }

    /// The empirical mean of a linear functional with its Monte Carlo standard error.
    ///
    /// # Errors
    /// [`ResultLawError::Undefined`] when the effective size is not above one; shape and
    /// cancellation errors as [`Self::tail_probability`].
    pub fn mean_statement(
        &self,
        functional: &LinearFunctional,
        settings: &EmpiricalSettings,
        ctx: &ExecutionContext,
    ) -> Result<EmpiricalMean, ResultLawError> {
        functional.check_dimension(self.dimension())?;
        self.mean_of_row_function(|row| functional.apply(row), settings, ctx)
    }
}
