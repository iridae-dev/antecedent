//! Conformal intervals for a predictive law, from the operations the law declares.
//!
//! An interval here is built from two sets of values: what each calibration law declares (its
//! mean, or its quantiles at two levels) beside the realised outcomes, and what each test law
//! declares. The calibration outcomes are scored against the laws that were fixed before them,
//! and the interval is the test law's declared value widened by the conformal rank of those
//! scores. Nothing is approximated from another operation: a law that does not declare the
//! operation the chosen method needs is a typed refusal that names the law and the operation,
//! and no draw is counted to stand in for a CDF or a quantile.
//!
//! | Method | Premise stated on the interval | Guarantee |
//! |--------|--------------------------------|-----------|
//! | [`ConformalMethod::Split`] | calibration and test rows are exchangeable and the law was fixed without the calibration rows | marginal coverage, finite sample |
//! | [`ConformalMethod::Rolling`], [`ConformalMethod::Weighted`] | weights fixed before the calibration outcomes are seen; test weight one; rows not exchangeable | marginal coverage up to `sum(w_i d_i) / (sum(w) + 1)`, each `d_i` the total variation in `[0, 1]` of that calibration row's law from the test law, or the gap not computed |
//! | [`ConformalMethod::Adaptive`] | a dependent sequence, no distributional assumption | long-run frequency of misses over the sequence |
//! | [`ConformalMethod::ConformalizedQuantile`] | as split, from the law's declared quantiles | marginal coverage, finite sample |
//!
//! No method claims conditional coverage. A method whose premise the design cannot meet is
//! refused; it is never replaced by another method. The interval carries the premise it rests
//! on, the calibration count and the rank used.
//!
//! The value extraction ([`law_values`]) and the calibration ([`calibrate`]) are separate so
//! that a stored interval replays from the stored values with no law in hand.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashSet;

use antecedent_core::execution::AdmissionError;
use antecedent_core::{ExecutionContext, reason_code};
use antecedent_stats::conformal::{
    AdaptiveConformalState, AdaptiveLevel, ConformalError, ConformalPremise, CoverageBound,
    adaptive_conformal_run, conformal_rank, conformalized_quantile_correction,
    split_rank_and_width, weighted_conformal, window_weights,
};
use antecedent_stats::result_law::{DeclaredLaw, DrawsLaw, LinearFunctional, Operation};

use crate::conformal_admission::predictor_source;
use crate::predictive_assessment::{FitDeclaration, ObservationKey};

/// Namespaced `detail` slots of the conformal interval refusals.
pub mod detail {
    pub use antecedent_core::reason_details::conformal_interval::{
        ASSUMPTION_REQUIRED, CALIBRATION_OVERLAPS_FIT, CANCELLED, INVALID_ARTIFACT,
        INVALID_REQUEST, LAW_IDENTITY_MISMATCH, LAW_NOT_SCALAR, OPERATION_NOT_DECLARED,
        OVERLAP_UNDECIDED, REPLAY_MISMATCH, RESOURCE_LIMIT_EXCEEDED, UNIT_NOT_SUPPORTED,
    };
}

/// Typed refusal of a conformal interval.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("{detail}: {message}")]
pub struct ConformalIntervalError {
    /// Registered reason code.
    pub code: &'static str,
    /// Namespaced `conformal_interval.*` detail.
    pub detail: &'static str,
    /// What was refused and what would support the request.
    pub message: String,
}

impl ConformalIntervalError {
    /// A refusal with an explicit code and detail.
    #[must_use]
    pub fn new(code: &'static str, detail: &'static str, message: impl Into<String>) -> Self {
        Self { code, detail, message: message.into() }
    }

    /// `invalid_argument` with detail `conformal_interval.invalid_request`.
    #[must_use]
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(reason_code!("invalid_argument"), detail::INVALID_REQUEST, message)
    }

    fn cancelled() -> Self {
        Self::new(
            reason_code!("cancelled_no_claim"),
            detail::CANCELLED,
            "the calibration was cancelled before a result existed; this is not a verdict on the \
             law. Rerun without cancellation.",
        )
    }

    fn resource(message: impl Into<String>) -> Self {
        Self::new(
            reason_code!("execution_resource_limit"),
            detail::RESOURCE_LIMIT_EXCEEDED,
            message,
        )
    }
}

impl From<ConformalError> for ConformalIntervalError {
    fn from(error: ConformalError) -> Self {
        match error {
            ConformalError::Cancelled => Self::cancelled(),
            ConformalError::ResourceLimit { .. } | ConformalError::Admission { .. } => {
                Self::resource(error.to_string())
            }
            other => Self::invalid(other.to_string()),
        }
    }
}

fn admission(error: AdmissionError) -> ConformalIntervalError {
    match error {
        AdmissionError::Cancelled => ConformalIntervalError::cancelled(),
        other => ConformalIntervalError::resource(other.to_string()),
    }
}

/// Which construction an interval is.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ConformalVariant {
    /// Split conformal on the absolute residual about the declared mean.
    Split,
    /// Weighted conformal over a rolling window of the latest calibration rows.
    Rolling,
    /// Weighted conformal with declared weights.
    Weighted,
    /// Adaptive conformal inference over a dependent sequence.
    Adaptive,
    /// Conformalized quantiles from the declared quantiles at two levels.
    ConformalizedQuantile,
}

impl ConformalVariant {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Split => "split",
            Self::Rolling => "rolling",
            Self::Weighted => "weighted",
            Self::Adaptive => "adaptive",
            Self::ConformalizedQuantile => "conformalized_quantile",
        }
    }

    /// The operation a law must declare for this variant.
    #[must_use]
    pub const fn operation(self) -> Operation {
        match self {
            Self::ConformalizedQuantile => Operation::Quantile,
            _ => Operation::Mean,
        }
    }
}

/// The method and its declared parameters.
///
/// Calibration rows are in time order for the rolling, weighted and adaptive methods; the last
/// row is the latest.
#[derive(Clone, Debug, PartialEq)]
pub enum ConformalMethod {
    /// Split conformal: exchangeable calibration and test rows.
    Split,
    /// Rolling calibration: the latest `window` rows carry weight one and the others zero. With
    /// declared total-variation `distances` (one per calibration row, in `[0, 1]`) the coverage
    /// gap is computed; without them it is not.
    Rolling {
        /// Rows in the window, at least one.
        window: usize,
        /// Declared distances, one per calibration row.
        distances: Option<Vec<f64>>,
    },
    /// Declared per-row weights, with optional declared distances.
    Weighted {
        /// One non-negative weight per calibration row.
        weights: Vec<f64>,
        /// Declared distances, one per calibration row.
        distances: Option<Vec<f64>>,
    },
    /// Adaptive conformal inference for a dependent sequence: at each step the level is moved
    /// by the declared step size, the calibration set being the residuals of the last `window`
    /// steps.
    Adaptive {
        /// The step size, finite and positive.
        gamma: f64,
        /// Steps whose residuals form the calibration set, at least one.
        window: usize,
        /// The level the recursion starts from; the target level when absent.
        initial_alpha: Option<f64>,
    },
    /// Conformalized quantiles from the declared quantiles at `lower_level` and `upper_level`.
    /// A law whose quantile is a certified bracket contributes its midpoint at `tolerance`.
    ConformalizedQuantile {
        /// The lower level, in `(0, upper_level)`.
        lower_level: f64,
        /// The upper level, below one.
        upper_level: f64,
        /// The bracket tolerance the quantiles are asked at.
        tolerance: f64,
    },
}

impl ConformalMethod {
    /// The construction.
    #[must_use]
    pub const fn variant(&self) -> ConformalVariant {
        match self {
            Self::Split => ConformalVariant::Split,
            Self::Rolling { .. } => ConformalVariant::Rolling,
            Self::Weighted { .. } => ConformalVariant::Weighted,
            Self::Adaptive { .. } => ConformalVariant::Adaptive,
            Self::ConformalizedQuantile { .. } => ConformalVariant::ConformalizedQuantile,
        }
    }
}

/// What each law declares, in row order: the input of a calibration.
#[derive(Clone, Debug, PartialEq)]
pub enum LawValues {
    /// The declared mean of each law.
    Means(Vec<f64>),
    /// The declared quantiles of each law at the lower and the upper level.
    Quantiles {
        /// The lower-level quantile of each law.
        lower: Vec<f64>,
        /// The upper-level quantile of each law.
        upper: Vec<f64>,
    },
}

impl LawValues {
    /// The number of laws.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Means(values) => values.len(),
            Self::Quantiles { lower, .. } => lower.len(),
        }
    }

    /// Whether there are no laws.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Read the fixed predictor of each law for `method`, in row order.
///
/// The predictor is what the law declares (its mean, or its quantiles at two levels); a law that
/// declares neither and retains draws is read through them (the weighted mean of the draws, or
/// their weighted empirical quantiles), which the interval labels as an empirical predictor
/// ([`PredictorSource`]). Every law is checked before any is evaluated: a law that declares no
/// operation to read the predictor from, or that has more than one coordinate, refuses the whole
/// request and names the law by its position.
///
/// # Errors
/// [`detail::OPERATION_NOT_DECLARED`], [`detail::LAW_NOT_SCALAR`], a refusal of a declared
/// operation for these parameters, an exceeded memory limit and a cancellation.
pub fn law_values(
    laws: &[DeclaredLaw],
    method: &ConformalMethod,
    ctx: &ExecutionContext,
) -> Result<LawValues, ConformalIntervalError> {
    law_values_for_rows(laws, method, laws.len(), ctx)
}

/// Read one fixed split predictor repeated over the calibration rows.
/// The admission charge and cancellation checks cover the expanded values.
///
/// # Errors
/// As for [`law_values`].
#[doc(hidden)]
pub fn fixed_split_values(
    law: &DeclaredLaw,
    rows: usize,
    ctx: &ExecutionContext,
) -> Result<LawValues, ConformalIntervalError> {
    let laws = if rows == 0 { &[][..] } else { std::slice::from_ref(law) };
    law_values_for_rows(laws, &ConformalMethod::Split, rows, ctx)
}

fn law_values_for_rows(
    laws: &[DeclaredLaw],
    method: &ConformalMethod,
    rows: usize,
    ctx: &ExecutionContext,
) -> Result<LawValues, ConformalIntervalError> {
    let variant = method.variant();
    let operation = variant.operation();
    for (index, declared) in laws.iter().enumerate() {
        if predictor_source(variant, declared).is_none() {
            return Err(ConformalIntervalError::new(
                reason_code!("external_capability_missing"),
                detail::OPERATION_NOT_DECLARED,
                format!(
                    "law {index} is a {} law and neither declares {operation} nor retains draws \
                     to read it from; a {} interval needs a fixed predictor, and nothing is \
                     approximated from another operation. Supply a law that declares it",
                    declared.law().form(),
                    variant.name()
                ),
            ));
        }
        if declared.law().dimension() != 1 {
            return Err(ConformalIntervalError::new(
                reason_code!("invalid_argument"),
                detail::LAW_NOT_SCALAR,
                format!(
                    "law {index} has {} coordinates; an interval is for a scalar outcome",
                    declared.law().dimension()
                ),
            ));
        }
    }
    let width = size_of::<f64>() as u64 * 2;
    let bytes = (rows as u64).saturating_mul(width);
    let _lease = ctx.acquire_admission(0, bytes).map_err(admission)?;
    let poll = |index: usize| {
        if index.is_multiple_of(1024) && ctx.cancellation.is_cancelled() {
            Err(ConformalIntervalError::cancelled())
        } else {
            Ok(())
        }
    };
    let law_error = |index: usize, error: &antecedent_stats::result_law::ResultLawError| {
        ConformalIntervalError::invalid(format!("law {index}: {error}"))
    };
    if let ConformalMethod::ConformalizedQuantile { lower_level, upper_level, tolerance } = method {
        let levels_ok = lower_level.is_finite()
            && upper_level.is_finite()
            && 0.0 < *lower_level
            && lower_level < upper_level
            && *upper_level < 1.0;
        if !levels_ok {
            return Err(ConformalIntervalError::invalid(format!(
                "quantile levels {lower_level} and {upper_level} are not 0 < lower < upper < 1"
            )));
        }
        let functional = LinearFunctional::coordinate(1, 0)
            .map_err(|error| ConformalIntervalError::invalid(error.to_string()))?;
        let mut lower = Vec::with_capacity(laws.len());
        let mut upper = Vec::with_capacity(laws.len());
        for (index, declared) in laws.iter().enumerate() {
            poll(index)?;
            if declared.declares(Operation::Quantile) {
                let law = declared.law();
                let lo = law
                    .quantile(&functional, *lower_level, *tolerance, ctx)
                    .map_err(|error| law_error(index, &error))?;
                let hi = law
                    .quantile(&functional, *upper_level, *tolerance, ctx)
                    .map_err(|error| law_error(index, &error))?;
                lower.push(lo.midpoint());
                upper.push(hi.midpoint());
            } else if let Some(draws) = declared.law().as_draws() {
                let sorted = sorted_draws(draws, ctx)?;
                lower.push(sorted.quantile(*lower_level));
                upper.push(sorted.quantile(*upper_level));
            }
        }
        Ok(LawValues::Quantiles { lower, upper })
    } else {
        let mut means = Vec::with_capacity(rows);
        for (index, declared) in laws.iter().enumerate() {
            poll(index)?;
            if declared.declares(Operation::Mean) {
                let mean = declared.law().mean().map_err(|error| law_error(index, &error))?;
                means.push(mean[0]);
            } else if let Some(draws) = declared.law().as_draws() {
                means.push(draws_mean(draws));
            }
        }
        if rows > laws.len() {
            debug_assert_eq!(means.len(), 1);
            let value = means[0];
            for start in (0..rows).step_by(1024) {
                if start != 0 {
                    poll(start)?;
                }
                means.resize((start + 1024).min(rows), value);
            }
        }
        Ok(LawValues::Means(means))
    }
}

/// The weighted mean of the retained draws of a scalar law: the empirical predictor of a law
/// that declares no mean.
fn draws_mean(draws: &DrawsLaw) -> f64 {
    let values = draws.values();
    match draws.weights() {
        None => values.iter().sum::<f64>() / values.len() as f64,
        Some(weights) => {
            let total: f64 = weights.iter().sum();
            values.iter().zip(weights).map(|(value, weight)| value * weight).sum::<f64>() / total
        }
    }
}

/// Retained draws of a scalar law sorted ascending, each with the running total weight.
struct SortedDraws {
    cumulative: Vec<(f64, f64)>,
    total: f64,
}

impl SortedDraws {
    /// The weighted empirical quantile `inf { x : F(x) >= p }`: for equal weights the order
    /// statistic of rank `ceil(n p)`.
    fn quantile(&self, p: f64) -> f64 {
        let index = self.cumulative.partition_point(|&(_, running)| running / self.total < p);
        self.cumulative[index.min(self.cumulative.len() - 1)].0
    }
}

fn sorted_draws(
    draws: &DrawsLaw,
    ctx: &ExecutionContext,
) -> Result<SortedDraws, ConformalIntervalError> {
    let bytes = (draws.len() as u64).saturating_mul(2 * size_of::<f64>() as u64);
    let _lease = ctx.acquire_admission(0, bytes).map_err(admission)?;
    let weights = draws.weights();
    let mut pairs: Vec<(f64, f64)> = draws
        .values()
        .iter()
        .enumerate()
        .map(|(row, value)| (*value, weights.map_or(1.0, |weights| weights[row])))
        .collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut running = 0.0;
    for entry in &mut pairs {
        running += entry.1;
        entry.1 = running;
    }
    Ok(SortedDraws { cumulative: pairs, total: running })
}

/// What kind of region an interval is.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IntervalShape {
    /// A bounded interval, `lower <= upper` unless it `crossed`.
    Finite,
    /// The whole line: the calibration is too small for the level, or the level moved to
    /// zero. Its coverage is one; it carries no information.
    WholeLine,
    /// No point is covered (the adaptive level reached one). `lower` is `+infinity` and
    /// `upper` is `-infinity`.
    Empty,
}

/// One interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntervalBounds {
    /// The lower end; `-infinity` for the whole line.
    pub lower: f64,
    /// The upper end; `+infinity` for the whole line.
    pub upper: f64,
    /// The kind of region.
    pub shape: IntervalShape,
    /// Whether the bounds of the quantile variant crossed (a negative correction larger than
    /// half the band); they are returned as computed.
    pub crossed: bool,
}

impl IntervalBounds {
    fn around(centre: f64, half_width: f64) -> Self {
        if half_width.is_infinite() {
            Self::whole_line()
        } else {
            Self {
                lower: centre - half_width,
                upper: centre + half_width,
                shape: IntervalShape::Finite,
                crossed: false,
            }
        }
    }

    const fn whole_line() -> Self {
        Self {
            lower: f64::NEG_INFINITY,
            upper: f64::INFINITY,
            shape: IntervalShape::WholeLine,
            crossed: false,
        }
    }

    const fn empty() -> Self {
        Self {
            lower: f64::INFINITY,
            upper: f64::NEG_INFINITY,
            shape: IntervalShape::Empty,
            crossed: false,
        }
    }
}

/// The adaptive recursion over the calibration sequence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveSummary {
    /// The declared step size.
    pub gamma: f64,
    /// The declared window of calibration steps.
    pub window: usize,
    /// The level the recursion started from.
    pub initial_alpha: f64,
    /// Steps taken over the calibration sequence.
    pub steps: u64,
    /// Steps whose interval missed.
    pub misses: u64,
    /// The realised miss frequency over the sequence.
    pub miss_frequency: f64,
    /// The level the test intervals are built at.
    pub final_alpha: f64,
    /// The deterministic bound on `|miss frequency - alpha|` over the sequence.
    pub long_run_bound: f64,
}

/// The calibrated intervals and what they rest on.
#[derive(Clone, Debug, PartialEq)]
pub struct ConformalOutcome {
    /// The construction.
    pub variant: ConformalVariant,
    /// The miscoverage level.
    pub alpha: f64,
    /// The exchangeability or dependence premise the intervals rest on.
    pub premise: ConformalPremise,
    /// The calibration observations used (the window length for the adaptive variant).
    pub calibration_count: usize,
    /// Calibration rows that carry weight (equal to the count except where a window or zero
    /// weights exclude rows).
    pub effective_rows: usize,
    /// The 1-indexed rank used, for the variants defined by a rank.
    pub rank: Option<usize>,
    /// The half-width (residual variants) or the correction (quantile variant); `+infinity`
    /// when the interval is the whole line and `-infinity` when it is empty.
    pub width: f64,
    /// The marginal coverage lower bound the premise supports.
    pub coverage_lower_bound: CoverageBound,
    /// The coverage gap of the weighted variants, when distances were declared.
    pub coverage_gap: CoverageBound,
    /// The adaptive recursion, for the adaptive variant.
    pub adaptive: Option<AdaptiveSummary>,
    /// One interval per test law, in order.
    pub intervals: Vec<IntervalBounds>,
}

impl ConformalOutcome {
    /// The premise as a sentence.
    #[must_use]
    pub const fn assumption(&self) -> &'static str {
        self.premise.statement()
    }
}

/// Refuse unless the calibration observations share none with the observations the law was
/// fitted on.
///
/// Calibrating on fitting rows makes the residuals optimistically small and the interval too
/// narrow with no signal in the result, so a declared overlap is refused, and so is an overlap
/// the evidence ledger cannot decide: a fit that is not declared, and any identity minted from a
/// caller-chosen name (a namespace disjoint from the ledger's, in which disjointness cannot be
/// seen). A per-case fit declaration is checked case by case against that case's own
/// calibration observation, as a rolling forecast is fitted on what precedes each case.
///
/// # Errors
/// `evidence_double_counted` with [`detail::CALIBRATION_OVERLAPS_FIT`] for a shared
/// observation, `evidence_overlap_unknown` with [`detail::OVERLAP_UNDECIDED`] for an undecidable
/// overlap, and `invalid_argument` for per-case declarations that do not align with the
/// calibration observations or nest.
pub fn check_calibration_disjoint(
    fit: &FitDeclaration,
    calibration: &[ObservationKey],
) -> Result<(), ConformalIntervalError> {
    let undecided = |why: &str| {
        ConformalIntervalError::new(
            reason_code!("evidence_overlap_unknown"),
            detail::OVERLAP_UNDECIDED,
            format!(
                "{why}; independence of the calibration observations from the fitting \
                 observations is never assumed. Declare the row-level observations of both \
                 through the evidence ledger"
            ),
        )
    };
    let overlap = |shared: usize| {
        ConformalIntervalError::new(
            reason_code!("evidence_double_counted"),
            detail::CALIBRATION_OVERLAPS_FIT,
            format!(
                "{shared} calibration observations were used to fit the law, so its residuals \
                 are optimistically small and the interval would be too narrow. Calibrate on \
                 observations outside the fitting set"
            ),
        )
    };
    if calibration.iter().any(ObservationKey::is_caller_minted) {
        return Err(undecided(
            "the calibration identities were minted from caller-chosen names, a namespace \
             disjoint from the evidence ledger",
        ));
    }
    match fit {
        FitDeclaration::NotFitted => Ok(()),
        FitDeclaration::Undeclared { reason } => {
            Err(undecided(&format!("what the law was fitted on is not declared ({reason})")))
        }
        FitDeclaration::FittedOn(keys) => {
            if keys.iter().any(ObservationKey::is_caller_minted) {
                return Err(undecided("the fit identities were minted from caller-chosen names"));
            }
            let fitted: HashSet<&ObservationKey> = keys.iter().collect();
            let shared = calibration.iter().filter(|key| fitted.contains(key)).count();
            if shared == 0 { Ok(()) } else { Err(overlap(shared)) }
        }
        FitDeclaration::PerCase(cases) => {
            if cases.len() != calibration.len() {
                return Err(ConformalIntervalError::invalid(
                    "per-case fit declarations must align with the calibration observations",
                ));
            }
            let mut shared = 0;
            for (case, key) in cases.iter().zip(calibration) {
                match case {
                    FitDeclaration::NotFitted => {}
                    FitDeclaration::Undeclared { reason } => {
                        return Err(undecided(&format!(
                            "what a case's law was fitted on is not declared ({reason})"
                        )));
                    }
                    FitDeclaration::FittedOn(keys) => {
                        if keys.iter().any(ObservationKey::is_caller_minted) {
                            return Err(undecided(
                                "a case's fit identities were minted from caller-chosen names",
                            ));
                        }
                        shared += usize::from(keys.contains(key));
                    }
                    FitDeclaration::PerCase(_) => {
                        return Err(ConformalIntervalError::invalid(
                            "per-case fit declarations cannot be nested",
                        ));
                    }
                }
            }
            if shared == 0 { Ok(()) } else { Err(overlap(shared)) }
        }
    }
}

fn check_finite(values: &[f64], what: &str) -> Result<(), ConformalIntervalError> {
    match values.iter().position(|v| !v.is_finite()) {
        Some(index) => {
            Err(ConformalIntervalError::invalid(format!("{what} {index} is not finite")))
        }
        None => Ok(()),
    }
}

fn residuals(
    predictions: &[f64],
    outcomes: &[f64],
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, ConformalIntervalError> {
    let bytes = (predictions.len() as u64).saturating_mul(size_of::<f64>() as u64);
    let _lease = ctx.acquire_admission(0, bytes).map_err(admission)?;
    Ok(predictions.iter().zip(outcomes).map(|(p, y)| (y - p).abs()).collect())
}

/// Calibrate the method on the calibration values and outcomes and build one interval per test
/// law.
///
/// `calibration` and `outcomes` have one row per calibration observation (in time order for the
/// rolling, weighted and adaptive methods); `test` has one row per interval wanted. The values
/// must be those [`law_values`] reads for the same method: means for every method but the
/// quantile one, quantile pairs for it.
///
/// # Errors
/// A level outside `(0, 1)`, rows that disagree in count, non-finite values, weights, distances,
/// window or step size the method refuses, an exceeded memory limit and a cancellation.
pub fn calibrate(
    method: &ConformalMethod,
    alpha: f64,
    calibration: &LawValues,
    outcomes: &[f64],
    test: &LawValues,
    ctx: &ExecutionContext,
) -> Result<ConformalOutcome, ConformalIntervalError> {
    if calibration.len() != outcomes.len() {
        return Err(ConformalIntervalError::invalid(format!(
            "{} calibration laws for {} outcomes; one outcome per law is required",
            calibration.len(),
            outcomes.len()
        )));
    }
    if calibration.is_empty() {
        return Err(ConformalIntervalError::invalid(
            "the calibration needs at least one observation",
        ));
    }
    if test.is_empty() {
        return Err(ConformalIntervalError::invalid("at least one test law is needed"));
    }
    check_finite(outcomes, "calibration outcome")?;
    match (method, calibration, test) {
        (
            ConformalMethod::ConformalizedQuantile { .. },
            LawValues::Quantiles { lower, upper },
            LawValues::Quantiles { lower: test_lower, upper: test_upper },
        ) => {
            check_finite(lower, "calibration lower quantile")?;
            check_finite(upper, "calibration upper quantile")?;
            check_finite(test_lower, "test lower quantile")?;
            check_finite(test_upper, "test upper quantile")?;
            if test_lower.len() != test_upper.len() {
                return Err(ConformalIntervalError::invalid("test quantile rows disagree"));
            }
            let correction = conformalized_quantile_correction(lower, upper, outcomes, alpha, ctx)?;
            let intervals = test_lower
                .iter()
                .zip(test_upper)
                .map(|(lo, hi)| {
                    if correction.is_vacuous() {
                        return Ok(IntervalBounds::whole_line());
                    }
                    correction.interval(*lo, *hi).map(|bounds| IntervalBounds {
                        lower: bounds.lower(),
                        upper: bounds.upper(),
                        shape: IntervalShape::Finite,
                        crossed: bounds.crossed(),
                    })
                })
                .collect::<Result<Vec<_>, ConformalError>>()?;
            Ok(ConformalOutcome {
                variant: ConformalVariant::ConformalizedQuantile,
                alpha,
                premise: correction.premise(),
                calibration_count: correction.n(),
                effective_rows: correction.n(),
                rank: Some(correction.k()),
                width: correction.correction(),
                coverage_lower_bound: CoverageBound::Computed(correction.coverage_lower_bound()),
                coverage_gap: CoverageBound::NotComputed,
                adaptive: None,
                intervals,
            })
        }
        (ConformalMethod::ConformalizedQuantile { .. }, _, _) => {
            Err(ConformalIntervalError::invalid(
                "a conformalized quantile interval needs the declared quantiles of every law",
            ))
        }
        (_, LawValues::Means(predictions), LawValues::Means(test_means)) => {
            check_finite(predictions, "calibration mean")?;
            check_finite(test_means, "test mean")?;
            calibrate_means(method, alpha, predictions, outcomes, test_means, ctx)
        }
        _ => Err(ConformalIntervalError::invalid(
            "this method needs the declared mean of every law, not quantiles",
        )),
    }
}

#[allow(clippy::too_many_lines, reason = "the mean calibration reads in order in one place")]
fn calibrate_means(
    method: &ConformalMethod,
    alpha: f64,
    predictions: &[f64],
    outcomes: &[f64],
    test_means: &[f64],
    ctx: &ExecutionContext,
) -> Result<ConformalOutcome, ConformalIntervalError> {
    let scores = residuals(predictions, outcomes, ctx)?;
    let n = scores.len();
    match method {
        ConformalMethod::Split => {
            // Only the lower bound is part of this outcome. The upper bound
            // would require a full sort to establish distinctness.
            let (rank, width) = split_rank_and_width(&scores, alpha, ctx)?;
            Ok(ConformalOutcome {
                variant: ConformalVariant::Split,
                alpha,
                premise: ConformalPremise::ExchangeableFixedPredictor,
                calibration_count: rank.n(),
                effective_rows: rank.n(),
                rank: Some(rank.k()),
                width,
                coverage_lower_bound: CoverageBound::Computed(1.0 - rank.alpha()),
                coverage_gap: CoverageBound::NotComputed,
                adaptive: None,
                intervals: test_means
                    .iter()
                    .map(|mean| IntervalBounds::around(*mean, width))
                    .collect(),
            })
        }
        ConformalMethod::Rolling { window, distances } => {
            let weights = window_weights(n, *window)?;
            let effective = (*window).min(n);
            weighted(
                ConformalVariant::Rolling,
                &scores,
                &weights,
                distances.as_deref(),
                alpha,
                effective,
                test_means,
                ctx,
            )
        }
        ConformalMethod::Weighted { weights, distances } => {
            let effective = weights.iter().filter(|w| **w > 0.0).count();
            weighted(
                ConformalVariant::Weighted,
                &scores,
                weights,
                distances.as_deref(),
                alpha,
                effective,
                test_means,
                ctx,
            )
        }
        ConformalMethod::Adaptive { gamma, window, initial_alpha } => {
            let initial = initial_alpha.unwrap_or(alpha);
            let state = AdaptiveConformalState::with_initial_alpha(alpha, *gamma, initial)?;
            let run = adaptive_conformal_run(predictions, outcomes, *window, state, ctx)?;
            let last = *run.final_state();
            let used = (*window).min(n);
            let mut tail: Vec<f64> = scores[n - used..].to_vec();
            tail.sort_by(f64::total_cmp);
            let (width, rank, shape) = match last.interval_level() {
                AdaptiveLevel::Infinite => (f64::INFINITY, None, IntervalShape::WholeLine),
                AdaptiveLevel::Empty => (f64::NEG_INFINITY, None, IntervalShape::Empty),
                AdaptiveLevel::Level(level) => {
                    let rank = conformal_rank(used, level)?;
                    if rank.is_vacuous() {
                        (f64::INFINITY, Some(rank.k()), IntervalShape::WholeLine)
                    } else {
                        (tail[rank.k() - 1], Some(rank.k()), IntervalShape::Finite)
                    }
                }
                _ => {
                    return Err(ConformalIntervalError::invalid(
                        "the adaptive recursion reached a level this reader does not know",
                    ));
                }
            };
            let intervals = test_means
                .iter()
                .map(|mean| match shape {
                    IntervalShape::Finite => IntervalBounds::around(*mean, width),
                    IntervalShape::WholeLine => IntervalBounds::whole_line(),
                    IntervalShape::Empty => IntervalBounds::empty(),
                })
                .collect();
            let steps = last.count();
            Ok(ConformalOutcome {
                variant: ConformalVariant::Adaptive,
                alpha,
                premise: run.premise(),
                calibration_count: used,
                effective_rows: used,
                rank,
                width,
                coverage_lower_bound: CoverageBound::NotComputed,
                coverage_gap: CoverageBound::NotComputed,
                adaptive: Some(AdaptiveSummary {
                    gamma: last.gamma(),
                    window: *window,
                    initial_alpha: last.initial_alpha(),
                    steps,
                    misses: last.errors(),
                    miss_frequency: last.error_frequency().unwrap_or(0.0),
                    final_alpha: last.alpha_t(),
                    long_run_bound: last.long_run_bound().unwrap_or(f64::INFINITY),
                }),
                intervals,
            })
        }
        ConformalMethod::ConformalizedQuantile { .. } => {
            Err(ConformalIntervalError::invalid("the method does not match the supplied values"))
        }
    }
}

#[allow(clippy::too_many_arguments, reason = "one weighted construction with its declared inputs")]
fn weighted(
    variant: ConformalVariant,
    scores: &[f64],
    weights: &[f64],
    distances: Option<&[f64]>,
    alpha: f64,
    effective_rows: usize,
    test_means: &[f64],
    ctx: &ExecutionContext,
) -> Result<ConformalOutcome, ConformalIntervalError> {
    let weighted = weighted_conformal(scores, weights, distances, alpha, ctx)?;
    Ok(ConformalOutcome {
        variant,
        alpha,
        premise: weighted.premise(),
        calibration_count: weighted.n(),
        effective_rows,
        rank: None,
        width: weighted.half_width(),
        coverage_lower_bound: weighted.coverage_lower_bound(),
        coverage_gap: weighted.coverage_gap(),
        adaptive: None,
        intervals: test_means
            .iter()
            .map(|mean| IntervalBounds::around(*mean, weighted.half_width()))
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(1)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn split_on_nine_residuals_takes_the_eighth() {
        // Predictions 0, outcomes with |y| = 1..9: scores 1..9. alpha = 0.2, n = 9:
        // k = ceil(10 * 0.8) = 8, so the half-width is the 8th smallest score, 8.
        let outcomes = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0];
        let calibration = LawValues::Means(vec![0.0; 9]);
        let test = LawValues::Means(vec![10.0]);
        let out = calibrate(&ConformalMethod::Split, 0.2, &calibration, &outcomes, &test, &ctx())
            .unwrap();
        assert_eq!((out.rank, out.calibration_count), (Some(8), 9));
        assert!(close(out.width, 8.0));
        assert!(close(out.intervals[0].lower, 2.0) && close(out.intervals[0].upper, 18.0));
        assert!(close(out.coverage_lower_bound.value().unwrap(), 0.8));
        assert_eq!(out.premise, ConformalPremise::ExchangeableFixedPredictor);
    }

    #[test]
    fn adaptive_moves_the_level_down_on_a_hit_and_up_on_a_miss() {
        // alpha = 0.5, gamma = 0.2, window 10, predictions 0, outcomes 1, 3, 0.
        // Step 1: empty window, whole line, hit; level 0.5 + 0.2 * 0.5 = 0.6.
        // Step 2: window {1}, rank ceil(2 * 0.4) = 1, half-width 1; residual 3 misses;
        //         level 0.6 + 0.2 * (0.5 - 1) = 0.5.
        // Step 3: window {1, 3}, rank ceil(3 * 0.5) = 2, half-width 3; residual 0 hits;
        //         level 0.5 + 0.2 * 0.5 = 0.6.
        // Test: window {0, 1, 3} at level 0.6, rank ceil(4 * 0.4) = 2, half-width 1.
        let outcomes = [1.0, 3.0, 0.0];
        let calibration = LawValues::Means(vec![0.0; 3]);
        let test = LawValues::Means(vec![10.0]);
        let method = ConformalMethod::Adaptive { gamma: 0.2, window: 10, initial_alpha: None };
        let out = calibrate(&method, 0.5, &calibration, &outcomes, &test, &ctx()).unwrap();
        let summary = out.adaptive.unwrap();
        assert_eq!((summary.steps, summary.misses), (3, 1));
        assert!(close(summary.final_alpha, 0.6));
        assert_eq!(out.rank, Some(2));
        assert!(close(out.intervals[0].lower, 9.0) && close(out.intervals[0].upper, 11.0));
        assert_eq!(out.premise, ConformalPremise::BoundedStepLongRunFrequency);
    }

    fn declared(law: antecedent_stats::result_law::ResultLaw) -> DeclaredLaw {
        use antecedent_core::SemanticDigest;
        use antecedent_stats::result_law::{
            Basis, ColumnCoordinate, Coordinates, LawDeclaration, LawEvidence, LawParts,
            OperationOrigin, ProviderSource, QuantityCoordinates, Reading, Regime, Subject,
        };
        let d = |tag: u8| SemanticDigest::from_bytes([tag; 32]);
        let quantity = QuantityCoordinates {
            population: d(2),
            regime: Regime::observed(),
            horizon: d(4),
            functional: d(5),
            units: d(6),
        };
        let declaration = LawDeclaration::new(LawParts {
            declaration: d(1),
            coordinates: Coordinates::uniform(ColumnCoordinate::new(quantity)),
            provider: d(7),
            source: ProviderSource::Native { mechanism_version: d(8) },
            reading: Reading::Observational,
            subject: Subject::Outcome,
            basis: Basis::Predictive,
            evidence: LawEvidence::none(),
        })
        .unwrap();
        DeclaredLaw::new(law, declaration, OperationOrigin::Form).unwrap()
    }

    #[test]
    fn fixed_split_expands_the_same_mean_bits_across_poll_boundaries() {
        use antecedent_stats::result_law::{GaussianLaw, NormalityBasis, ResultLaw};
        let law = declared(ResultLaw::Gaussian(
            GaussianLaw::new(vec![-0.0], &[1.0], NormalityBasis::DeclaredModelLaw).unwrap(),
        ));
        for n in [0, 1, 1023, 1024, 1025, 2049] {
            let expanded = vec![law.clone(); n];
            let LawValues::Means(expected) =
                law_values(&expanded, &ConformalMethod::Split, &ctx()).unwrap()
            else {
                unreachable!()
            };
            let LawValues::Means(actual) = fixed_split_values(&law, n, &ctx()).unwrap() else {
                unreachable!()
            };
            assert_eq!(actual.len(), expected.len());
            assert!(actual.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn a_sample_only_law_is_read_through_its_retained_draws() {
        use antecedent_stats::result_law::{AlignmentKey, ResultLaw};
        // Draws 0, 1, 2, 3 with equal weights: mean 6 / 4 = 1.5. The empirical quantile is
        // inf { x : F(x) >= p } with F = 1/4, 2/4, 3/4, 1: at p = 0.25 the value 0, at p = 0.75
        // the value 2 (F(1) = 0.5 < 0.75 <= F(2) = 0.75).
        let draws = DrawsLaw::new(vec![0.0, 1.0, 2.0, 3.0], 1, None, AlignmentKey::Unaligned)
            .map(ResultLaw::Draws)
            .unwrap();
        let laws = [declared(draws)];
        let LawValues::Means(means) = law_values(&laws, &ConformalMethod::Split, &ctx()).unwrap()
        else {
            panic!("a split interval reads means");
        };
        assert!(close(means[0], 1.5));
        let method = ConformalMethod::ConformalizedQuantile {
            lower_level: 0.25,
            upper_level: 0.75,
            tolerance: 1e-9,
        };
        let LawValues::Quantiles { lower, upper } = law_values(&laws, &method, &ctx()).unwrap()
        else {
            panic!("a conformalized quantile interval reads quantile pairs");
        };
        assert!(close(lower[0], 0.0) && close(upper[0], 2.0));
        // Weights 1, 1, 2 on 0, 1, 2: mean (0 + 1 + 4) / 4 = 1.25.
        let weighted = DrawsLaw::new(
            vec![0.0, 1.0, 2.0],
            1,
            Some(vec![1.0, 1.0, 2.0]),
            AlignmentKey::Unaligned,
        )
        .map(ResultLaw::Draws)
        .unwrap();
        let LawValues::Means(means) =
            law_values(&[declared(weighted)], &ConformalMethod::Split, &ctx()).unwrap()
        else {
            panic!("a split interval reads means");
        };
        assert!(close(means[0], 1.25));
    }

    #[test]
    fn a_law_that_declares_the_operation_and_retains_no_draws_is_refused_by_name() {
        use antecedent_stats::result_law::{MomentsLaw, ResultLaw};
        let moments = declared(ResultLaw::Moments(MomentsLaw::new(vec![0.0], &[1.0]).unwrap()));
        let method = ConformalMethod::ConformalizedQuantile {
            lower_level: 0.25,
            upper_level: 0.75,
            tolerance: 1e-9,
        };
        let error = law_values(&[moments], &method, &ctx()).unwrap_err();
        assert_eq!(error.detail, detail::OPERATION_NOT_DECLARED);
    }

    #[test]
    fn rolling_and_weighted_take_the_first_score_whose_weight_reaches_the_target_mass() {
        // Predictions 0, outcomes 1, -2, 3, -4, 5: scores 1..5 in time order; alpha = 0.4.
        // Rolling, window 3: weights (0, 0, 1, 1, 1), total 3, target mass 0.6 * (3 + 1) = 2.4;
        // by score the cumulative weights are 0, 0, 1, 2, 3, and the first to reach 2.4 is the
        // score 5. Equal weights of 1: total 5, target 0.6 * 6 = 3.6, cumulative 1, 2, 3, 4, 5:
        // the score 4, as split conformal's rank ceil(6 * 0.6) = 4.
        let outcomes = [1.0, -2.0, 3.0, -4.0, 5.0];
        let calibration = LawValues::Means(vec![0.0; 5]);
        let test = LawValues::Means(vec![10.0]);
        let rolling = ConformalMethod::Rolling { window: 3, distances: None };
        let out = calibrate(&rolling, 0.4, &calibration, &outcomes, &test, &ctx()).unwrap();
        assert!(close(out.width, 5.0));
        assert_eq!(out.rank, None);
        assert_eq!(out.premise, ConformalPremise::DeclaredWeights { distances_declared: false });
        let weighted = ConformalMethod::Weighted { weights: vec![1.0; 5], distances: None };
        let out = calibrate(&weighted, 0.4, &calibration, &outcomes, &test, &ctx()).unwrap();
        assert!(close(out.width, 4.0));
        assert!(close(out.intervals[0].lower, 6.0) && close(out.intervals[0].upper, 14.0));
        let split = calibrate(&ConformalMethod::Split, 0.4, &calibration, &outcomes, &test, &ctx())
            .unwrap();
        assert_eq!(split.rank, Some(4));
        assert!(close(split.width, out.width));
    }

    #[test]
    fn conformalized_quantiles_widen_the_declared_band_by_the_rank_of_the_scores() {
        // Every calibration band is [-1, 1] and the outcomes are 2..=10, so the scores
        // max(lo - y, y - hi) are y - 1 = 1..=9. alpha = 0.2, n = 9: k = ceil(10 * 0.8) = 8 and
        // the correction is 8; the test band [-1, 1] becomes [-9, 9].
        let method = ConformalMethod::ConformalizedQuantile {
            lower_level: 0.25,
            upper_level: 0.75,
            tolerance: 1e-9,
        };
        let outcomes: Vec<f64> = (2..=10).map(f64::from).collect();
        let calibration = LawValues::Quantiles { lower: vec![-1.0; 9], upper: vec![1.0; 9] };
        let test = LawValues::Quantiles { lower: vec![-1.0], upper: vec![1.0] };
        let out = calibrate(&method, 0.2, &calibration, &outcomes, &test, &ctx()).unwrap();
        assert_eq!(out.rank, Some(8));
        assert!(close(out.width, 8.0));
        assert!(close(out.intervals[0].lower, -9.0) && close(out.intervals[0].upper, 9.0));
        assert!(!out.intervals[0].crossed);
    }
}
