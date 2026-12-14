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
    pub const TARGET_MISMATCH: &str =
        antecedent_core::reason_details::predictive_assessment::TARGET_MISMATCH;
    /// The law and the observations are not about the same horizon.
    pub const HORIZON_MISMATCH: &str =
        antecedent_core::reason_details::predictive_assessment::HORIZON_MISMATCH;
    /// A law is not a well formed predictive law.
    pub const INVALID_LAW: &str =
        antecedent_core::reason_details::predictive_assessment::INVALID_LAW;
    /// The realized observations are not a well formed set.
    pub const INVALID_OBSERVATIONS: &str =
        antecedent_core::reason_details::predictive_assessment::INVALID_OBSERVATIONS;
    /// An outcome is not of the kind its law predicts.
    pub const OUTCOME_KIND: &str =
        antecedent_core::reason_details::predictive_assessment::OUTCOME_KIND;
    /// A requested score is not defined for a law.
    pub const SCORE_NOT_DEFINED: &str =
        antecedent_core::reason_details::predictive_assessment::SCORE_NOT_DEFINED;
    /// A requested diagnostic is not defined for a law.
    pub const DIAGNOSTIC_NOT_DEFINED: &str =
        antecedent_core::reason_details::predictive_assessment::DIAGNOSTIC_NOT_DEFINED;
    /// The log score is infinite at the realized outcome.
    pub const LOG_SCORE_INFINITE: &str =
        antecedent_core::reason_details::predictive_assessment::LOG_SCORE_INFINITE;
    /// The law is supplied as a callback.
    pub const LAW_CALLBACK_NOT_BUILT: &str =
        antecedent_core::reason_details::predictive_assessment::LAW_CALLBACK_NOT_BUILT;
    /// A provider identity is incomplete.
    pub const PROVIDER_IDENTITY_INCOMPLETE: &str =
        antecedent_core::reason_details::predictive_assessment::PROVIDER_IDENTITY_INCOMPLETE;
    /// The validation design is not well formed.
    pub const DESIGN_INVALID: &str =
        antecedent_core::reason_details::predictive_assessment::DESIGN_INVALID;
    /// An iid assumption was declared for a temporal or clustered design.
    pub const IID_NOT_SUPPORTED: &str =
        antecedent_core::reason_details::predictive_assessment::IID_NOT_SUPPORTED_FOR_DEPENDENT_DESIGN;
    /// The declared serial dependence is shorter than the forecast horizon implies.
    pub const SERIAL_LAG_BELOW_HORIZON: &str =
        antecedent_core::reason_details::predictive_assessment::SERIAL_LAG_BELOW_HORIZON;
    /// Too few clusters for a cluster-robust variance.
    pub const TOO_FEW_CLUSTERS: &str =
        antecedent_core::reason_details::predictive_assessment::TOO_FEW_CLUSTERS;
    /// Observations the law was fitted on are among the assessed ones.
    pub const IN_SAMPLE: &str = antecedent_core::reason_details::predictive_assessment::IN_SAMPLE;
    /// What the law was fitted on is not declared.
    pub const OVERLAP_UNKNOWN: &str =
        antecedent_core::reason_details::predictive_assessment::OVERLAP_UNKNOWN;
    /// A score or score-difference interval was requested without naming the predictor,
    /// score and level it is for.
    pub const INTERVAL_NOT_SUPPORTED: &str =
        antecedent_core::reason_details::predictive_assessment::INTERVAL_NOT_SUPPORTED;
    /// A score interval was requested for a predictor or score the assessment does not
    /// hold, at a level outside the supported range, or over case scores with no sampling
    /// variance.
    pub const INTERVAL_REQUEST_INVALID: &str =
        antecedent_core::reason_details::predictive_assessment::INTERVAL_REQUEST_INVALID;
    /// A score interval was requested over laws of more than one family.
    pub const INTERVAL_LAW_FAMILY_MIXED: &str =
        antecedent_core::reason_details::predictive_assessment::INTERVAL_LAW_FAMILY_MIXED;
    /// A score interval was requested with no declared dependence of the cases.
    pub const INTERVAL_DEPENDENCE_UNDECLARED: &str =
        antecedent_core::reason_details::predictive_assessment::INTERVAL_DEPENDENCE_UNDECLARED;
    /// A predictive score was offered as a causal claim.
    pub const NOT_A_CAUSAL_CLAIM: &str =
        antecedent_core::reason_details::predictive_assessment::NOT_A_CAUSAL_CLAIM;
    /// A predictive score was offered as a probability that a claim holds.
    pub const SCORE_NOT_PROBABILITY: &str =
        antecedent_core::reason_details::predictive_assessment::SCORE_NOT_PROBABILITY;
    /// A request that no count of cases, predictors or comparisons can satisfy.
    pub const BOUNDS_EXCEEDED: &str =
        antecedent_core::reason_details::predictive_assessment::BOUNDS_EXCEEDED;
    /// The scoring, comparison or diagnostic work, or the diagnostic memory, exceeds a limit of
    /// the execution context.
    pub const RESOURCE_LIMIT_EXCEEDED: &str =
        antecedent_core::reason_details::predictive_assessment::RESOURCE_LIMIT_EXCEEDED;
    /// An assessment record was offered for a law other than the one it is bound to.
    pub const SCOPE_LAW_MISMATCH: &str =
        antecedent_core::reason_details::predictive_assessment::SCOPE_LAW_MISMATCH;
    /// An assessment record was offered for a population other than the one it names.
    pub const SCOPE_POPULATION_MISMATCH: &str =
        antecedent_core::reason_details::predictive_assessment::SCOPE_POPULATION_MISMATCH;
    /// An assessment record was offered for a horizon other than the one it names.
    pub const SCOPE_HORIZON_MISMATCH: &str =
        antecedent_core::reason_details::predictive_assessment::SCOPE_HORIZON_MISMATCH;
    /// An assessment record was offered for a quantity or units other than the ones it names.
    pub const SCOPE_QUANTITY_MISMATCH: &str =
        antecedent_core::reason_details::predictive_assessment::SCOPE_QUANTITY_MISMATCH;
    /// An assessment record was offered for a scoring rule it did not compute.
    pub const SCOPE_SCORE_MISMATCH: &str =
        antecedent_core::reason_details::predictive_assessment::SCOPE_SCORE_MISMATCH;
    /// An assessment record carries no law identity, so it attests nothing for a law-bound use.
    pub const SCOPE_UNBOUND: &str =
        antecedent_core::reason_details::predictive_assessment::SCOPE_UNBOUND;
    /// A law has no result-law form, so an operation that needs a result law refuses it.
    pub const NO_RESULT_LAW_FORM: &str =
        antecedent_core::reason_details::predictive_assessment::NO_RESULT_LAW_FORM;
    /// The assessment was cancelled before a result existed.
    pub const CANCELLED: &str = antecedent_core::reason_details::predictive_assessment::CANCELLED;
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
