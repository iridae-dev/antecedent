//! Typed refusals of the predictive assessment contract.
//!
//! Every refusal carries a registered reason code, a namespaced
//! `predictive_assessment.*` detail and a message that states the declaration
//! or evidence that would support the request.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::reason_code;
use thiserror::Error;

/// Namespaced `detail` slots of the predictive assessment refusals.
pub mod detail {
    /// The law and the observations are not about the same quantity, population or units.
    pub const TARGET_MISMATCH: &str = "predictive_assessment.target_mismatch";
    /// The law and the observations are not about the same horizon.
    pub const HORIZON_MISMATCH: &str = "predictive_assessment.horizon_mismatch";
    /// A law is not a well formed predictive law.
    pub const INVALID_LAW: &str = "predictive_assessment.invalid_law";
    /// The realized observations are not a well formed set.
    pub const INVALID_OBSERVATIONS: &str = "predictive_assessment.invalid_observations";
    /// An outcome is not of the kind its law predicts.
    pub const OUTCOME_KIND: &str = "predictive_assessment.outcome_kind";
    /// A requested score is not defined for a law.
    pub const SCORE_NOT_DEFINED: &str = "predictive_assessment.score_not_defined";
    /// A requested diagnostic is not defined for a law.
    pub const DIAGNOSTIC_NOT_DEFINED: &str = "predictive_assessment.diagnostic_not_defined";
    /// The log score is infinite at the realized outcome.
    pub const LOG_SCORE_INFINITE: &str = "predictive_assessment.log_score_infinite";
    /// The law is supplied as a callback.
    pub const LAW_CALLBACK_NOT_BUILT: &str = "predictive_assessment.law_callback_not_built";
    /// A provider identity is incomplete.
    pub const PROVIDER_IDENTITY_INCOMPLETE: &str =
        "predictive_assessment.provider_identity_incomplete";
    /// The validation design is not well formed.
    pub const DESIGN_INVALID: &str = "predictive_assessment.design_invalid";
    /// An iid assumption was declared for a temporal or clustered design.
    pub const IID_NOT_SUPPORTED: &str =
        "predictive_assessment.iid_not_supported_for_dependent_design";
    /// The declared serial dependence is shorter than the forecast horizon implies.
    pub const SERIAL_LAG_BELOW_HORIZON: &str = "predictive_assessment.serial_lag_below_horizon";
    /// Too few clusters for a cluster-robust variance.
    pub const TOO_FEW_CLUSTERS: &str = "predictive_assessment.too_few_clusters";
    /// Observations the law was fitted on are among the assessed ones.
    pub const IN_SAMPLE: &str = "predictive_assessment.in_sample";
    /// What the law was fitted on is not declared.
    pub const OVERLAP_UNKNOWN: &str = "predictive_assessment.overlap_unknown";
    /// A score or score-difference interval was requested without naming the predictor,
    /// score and level it is for.
    pub const INTERVAL_NOT_SUPPORTED: &str = "predictive_assessment.interval_not_supported";
    /// A score interval was requested for a predictor or score the assessment does not
    /// hold, at a level outside the supported range, or over case scores with no sampling
    /// variance.
    pub const INTERVAL_REQUEST_INVALID: &str = "predictive_assessment.interval_request_invalid";
    /// A score interval was requested over laws of more than one family.
    pub const INTERVAL_LAW_FAMILY_MIXED: &str = "predictive_assessment.interval_law_family_mixed";
    /// A score interval was requested with no declared dependence of the cases.
    pub const INTERVAL_DEPENDENCE_UNDECLARED: &str =
        "predictive_assessment.interval_dependence_undeclared";
    /// A predictive score was offered as a causal claim.
    pub const NOT_A_CAUSAL_CLAIM: &str = "predictive_assessment.not_a_causal_claim";
    /// A predictive score was offered as a probability that a claim holds.
    pub const SCORE_NOT_PROBABILITY: &str = "predictive_assessment.score_not_probability";
    /// A request that no count of cases, predictors or comparisons can satisfy.
    pub const BOUNDS_EXCEEDED: &str = "predictive_assessment.bounds_exceeded";
    /// The scoring, comparison or diagnostic work, or the diagnostic memory, exceeds a limit of
    /// the execution context.
    pub const RESOURCE_LIMIT_EXCEEDED: &str =
        antecedent_core::reason_details::predictive_assessment::RESOURCE_LIMIT_EXCEEDED;
    /// An assessment record was offered for a law other than the one it is bound to.
    pub const SCOPE_LAW_MISMATCH: &str = "predictive_assessment.scope_law_mismatch";
    /// An assessment record was offered for a population other than the one it names.
    pub const SCOPE_POPULATION_MISMATCH: &str = "predictive_assessment.scope_population_mismatch";
    /// An assessment record was offered for a horizon other than the one it names.
    pub const SCOPE_HORIZON_MISMATCH: &str = "predictive_assessment.scope_horizon_mismatch";
    /// An assessment record was offered for a quantity or units other than the ones it names.
    pub const SCOPE_QUANTITY_MISMATCH: &str = "predictive_assessment.scope_quantity_mismatch";
    /// An assessment record was offered for a scoring rule it did not compute.
    pub const SCOPE_SCORE_MISMATCH: &str = "predictive_assessment.scope_score_mismatch";
    /// An assessment record carries no law identity, so it attests nothing for a law-bound use.
    pub const SCOPE_UNBOUND: &str = "predictive_assessment.scope_unbound";
    /// A law has no result-law form, so an operation that needs a result law refuses it.
    pub const NO_RESULT_LAW_FORM: &str = "predictive_assessment.no_result_law_form";
    /// The assessment was cancelled before a result existed.
    pub const CANCELLED: &str = "predictive_assessment.cancelled";
}

/// Typed refusal of the predictive assessment contract.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("{detail}: {message}")]
pub struct PredictiveAssessmentError {
    /// Registered reason code.
    pub code: &'static str,
    /// Namespaced `predictive_assessment.*` detail.
    pub detail: &'static str,
    /// Human-readable context, including what would support the request.
    pub message: String,
}

impl PredictiveAssessmentError {
    /// Registered reason code.
    #[must_use]
    pub const fn reason_code(&self) -> &'static str {
        self.code
    }

    /// Namespaced detail.
    #[must_use]
    pub const fn detail(&self) -> &'static str {
        self.detail
    }
}

pub(crate) fn refuse(
    code: &'static str,
    detail: &'static str,
    message: impl Into<String>,
) -> PredictiveAssessmentError {
    PredictiveAssessmentError { code, detail, message: message.into() }
}

pub(crate) fn invalid(
    detail: &'static str,
    message: impl Into<String>,
) -> PredictiveAssessmentError {
    refuse(reason_code!("invalid_argument"), detail, message)
}

pub(crate) fn unsupported(
    detail: &'static str,
    message: impl Into<String>,
) -> PredictiveAssessmentError {
    refuse(reason_code!("route_not_supported"), detail, message)
}

pub(crate) fn bounds(message: impl Into<String>) -> PredictiveAssessmentError {
    unsupported(detail::BOUNDS_EXCEEDED, message)
}

pub(crate) fn resource_limit(message: impl Into<String>) -> PredictiveAssessmentError {
    refuse(reason_code!("execution_resource_limit"), detail::RESOURCE_LIMIT_EXCEEDED, message)
}

pub(crate) fn cancelled() -> PredictiveAssessmentError {
    refuse(
        reason_code!("cancelled_no_claim"),
        detail::CANCELLED,
        "the assessment was cancelled before a result existed; this is not a verdict on the \
         predictive law. Rerun without cancellation.",
    )
}
