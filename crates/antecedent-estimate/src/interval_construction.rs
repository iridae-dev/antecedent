//! The interval construction an estimator declares, and the interval it publishes under it.
//!
//! The default publication of an estimator is its point and standard error. A construction
//! declares a model-based population interval instead: the endpoints, level and construction
//! travel with the estimate, so every reader of the study result sees the same interval and the
//! statement of what it assumes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Level of the interval a declared construction publishes.
pub const DECLARED_INTERVAL_LEVEL: f64 = 0.95;

/// The estimators that can declare an interval construction.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum IntervalEstimator {
    /// Cross-fitted augmented inverse-probability weighting (`aipw`).
    Aipw,
    /// Double machine learning (`dml`).
    Dml,
    /// The DR-learner (`dr.learner`).
    DrLearner,
    /// Balanced propensity weighting (`propensity.weighting`).
    PropensityWeighting,
}

impl IntervalEstimator {
    /// Stable estimator name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Aipw => "aipw",
            Self::Dml => "dml",
            Self::DrLearner => "dr.learner",
            Self::PropensityWeighting => "propensity.weighting",
        }
    }

    /// The estimator a stable name denotes.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Aipw, Self::Dml, Self::DrLearner, Self::PropensityWeighting]
            .into_iter()
            .find(|estimator| estimator.name() == name)
    }
}

/// The interval construction a static average-effect estimator is declared to publish.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum IntervalConstruction {
    /// The estimator's own point and standard error; no declared interval.
    #[default]
    Default,
    /// Complete-coefficient Gaussian population interval under independent homoskedastic
    /// arm-linear outcomes (cross-fitted AIPW, DML and DR-learner scores).
    PopulationLinear,
    /// Control-population interval under independent arm-linear conditional means with
    /// heteroskedastic outcome variances (AIPW ATC).
    PopulationLinearAtc,
    /// Model-assisted population score interval of a balanced weighting estimate.
    PopulationScore,
    /// Independent homoskedastic arm-linear population interval of a balanced weighting estimate.
    PopulationLinearScore,
}

impl IntervalConstruction {
    /// Stable wire name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::PopulationLinear => "population_linear",
            Self::PopulationLinearAtc => "population_linear_atc",
            Self::PopulationScore => "population_score",
            Self::PopulationLinearScore => "population_linear_score",
        }
    }

    /// The construction a wire name denotes.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        [
            Self::Default,
            Self::PopulationLinear,
            Self::PopulationLinearAtc,
            Self::PopulationScore,
            Self::PopulationLinearScore,
        ]
        .into_iter()
        .find(|construction| construction.name() == name)
    }

    /// Whether `estimator` forms this construction. `Default` is formed by every estimator;
    /// a fit under a construction its estimator does not form refuses.
    #[must_use]
    pub const fn is_formed_by_estimator(self, estimator: IntervalEstimator) -> bool {
        match self {
            Self::Default => true,
            Self::PopulationLinear => matches!(
                estimator,
                IntervalEstimator::Aipw | IntervalEstimator::Dml | IntervalEstimator::DrLearner
            ),
            Self::PopulationLinearAtc => matches!(estimator, IntervalEstimator::Aipw),
            Self::PopulationScore | Self::PopulationLinearScore => {
                matches!(estimator, IntervalEstimator::PropensityWeighting)
            }
        }
    }

    /// Whether the estimator named `estimator` forms this construction; an unknown name forms
    /// only `Default`.
    #[must_use]
    #[deprecated(
        since = "3.1.0",
        note = "use `is_formed_by_estimator` with `IntervalEstimator`; removed in 4.0"
    )]
    pub fn is_formed_by(self, estimator: &str) -> bool {
        match IntervalEstimator::from_name(estimator) {
            Some(estimator) => self.is_formed_by_estimator(estimator),
            None => matches!(self, Self::Default),
        }
    }

    /// What the construction assumes, as the published statement.
    #[must_use]
    pub const fn statement(self) -> &'static str {
        match self {
            Self::Default => "the estimator's point and standard error",
            Self::PopulationLinear => {
                "population interval under independent homoskedastic Gaussian arm-linear outcomes, \
                 including the complete training-fold outcome-fit uncertainty"
            }
            Self::PopulationLinearAtc => {
                "control-population interval under independent arm-linear conditional means with \
                 heteroskedastic outcome variances and an HC3 noise variance"
            }
            Self::PopulationScore => {
                "model-assisted population score interval of a balanced weighting estimate, \
                 with the population mass entering through a Fieller quadratic"
            }
            Self::PopulationLinearScore => {
                "population interval of a balanced weighting estimate under independent \
                 homoskedastic Gaussian arm-linear outcomes"
            }
        }
    }
}

/// The interval an estimate was published with under a declared construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeclaredInterval {
    /// The construction that formed the endpoints.
    pub construction: IntervalConstruction,
    /// Lower endpoint.
    pub lower: f64,
    /// Upper endpoint.
    pub upper: f64,
    /// Nominal level.
    pub level: f64,
}

/// `estimate` published under `construction`: the estimate of the interval, its endpoints and
/// the construction recorded beside its standard errors.
pub(crate) fn published(
    construction: IntervalConstruction,
    mut estimate: crate::EffectEstimate,
    lower: f64,
    upper: f64,
    level: f64,
) -> crate::EffectEstimate {
    estimate.uncertainty.declared_interval =
        Some(DeclaredInterval { construction, lower, upper, level });
    estimate
}

/// The refusal of a construction the estimator does not form.
pub(crate) const fn not_formed_by() -> crate::EstimationError {
    crate::EstimationError::unsupported_coded(
        antecedent_core::reason_code!("route_not_supported"),
        "the declared interval construction is not formed by this estimator",
    )
}

/// The refusal of a declared interval level outside the open unit interval. Every estimator that
/// declares a level checks it when it prepares, whether or not a construction publishes it, so
/// an unusable level never reaches a fit as a silent default.
pub(crate) fn require_interval_level(level: f64) -> Result<(), crate::EstimationError> {
    if level.is_finite() && level > 0.0 && level < 1.0 {
        return Ok(());
    }
    Err(crate::EstimationError::refused(
        antecedent_core::reason_code!("invalid_argument"),
        "the declared interval level must be finite and lie strictly between zero and one",
    ))
}
