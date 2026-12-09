//! A retained fitted effect model decides for a declared cohort.
//!
//! A fitted CATE map predicts conditional treatment contrasts. It does not give two
//! absolute potential-outcome means, a law of the contrast or an interval for a cohort.
//! This entry binds a verified retained model to a declared cohort (strict named feature
//! rows, row identities, finite normalized weights, target population and explicit outcome
//! units), checks every cohort row against the retained model's own support contract and
//! issues exactly one native quantity: the weighted mean treatment contrast, a
//! `mean_difference` coordinate bound to the cohort snapshot. That quantity feeds the
//! existing decision boundary as one mean, so only the expectation of an affine utility is
//! answered. Probability, quantile, nonlinear-utility and joint-law requests stay refused.
//!
//! The flow mirrors the original-result decision path:
//!
//! 1. [`FittedEffectModel::load`] verifies the exported analysis result (contract section,
//!    executed claim, no attested evidence) and retains its portable fitted payload, the
//!    original contrast, the support contract and the parent evidence;
//! 2. [`FittedEffectModel::decision_source`] binds a [`CohortBinding`] and issues a
//!    [`CohortDecisionSource`], exportable under its identity;
//! 3. [`cohort_decision_input`] and [`evaluate_cohort_decision`] hand it to the decision
//!    evaluator under a [`DecisionContract`] that names the exact coordinate.
//!
//! A cohort from a different population is accepted only under a declared covariate shift
//! ([`CovariateShiftDeclaration`]) with every row inside the support contract; the result
//! is point-only evidence under that assumption, labelled `Extrapolative`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use super::design_exports::design_crate::cohort_decision_input::{
    cohort_decision_input, cohort_forward_claim, cohort_mean_source, cohort_trust_evidence,
};
use antecedent_core::ExecutionContext;
use antecedent_design::composition_boundary::{
    BoundaryError, SupportPolicy, SupportedDecision, TrustRequirement, evaluate_with_support,
};
use antecedent_design::decision_contract::DecisionContract;
pub use antecedent_io::cohort_decision::{
    CATE_FUNCTIONAL_ID, COHORT_DECISION_ARTIFACT_KIND, COHORT_DECISION_VERSION,
    COHORT_FUNCTIONAL_ID, COVARIATE_SHIFT_ASSUMPTION, CohortBinding, CohortColumn,
    CohortDecisionSource, CohortExpectation, CohortOptions, CohortRefusal, ContrastDeclaration,
    CovariateShiftDeclaration, LawRequest, MAX_COHORT_ROWS, ParentIdentity, RetainedEffectModel,
    SupportReceipt, UncalibratedStandardError,
};

use super::compact_export::CompactExport;
use crate::analysis::supplied_terminal::{enter_family, rendered_question};
use crate::planner::lowered::ProgramCell;

/// A verified retained effect model.
///
/// Immutable: a new cohort needs a new [`CohortDecisionSource`], never a refit, and new
/// outcomes need a new fit and a new parent claim.
#[derive(Clone, Debug, PartialEq)]
pub struct FittedEffectModel {
    retained: RetainedEffectModel,
}

impl FittedEffectModel {
    /// Load the portable fitted effect of an exported, verified analysis result.
    ///
    /// # Errors
    /// An artifact whose contract section does not verify, an attested external estimate,
    /// a query that is not one mean-effect contrast of a hard-set treatment, a result with
    /// no portable fitted effect, or a predictor on a probability scale.
    pub fn load(artifact: &[u8]) -> Result<Self, CohortRefusal> {
        RetainedEffectModel::from_analysis_result(artifact, None).map(|retained| Self { retained })
    }

    /// As [`Self::load`], requiring the verified claim identity the caller retained.
    ///
    /// # Errors
    /// As [`Self::load`], and `cohort_decision.wrong_parent_identity` for another claim.
    pub fn load_expecting(artifact: &[u8], expected_claim: &str) -> Result<Self, CohortRefusal> {
        RetainedEffectModel::from_analysis_result(artifact, Some(expected_claim))
            .map(|retained| Self { retained })
    }

    /// Load a retained effect model after binding the original bytes to a saved identity.
    ///
    /// An expected claim, when supplied, is checked after the artifact has been bound.
    ///
    /// # Errors
    /// Returns a refusal for a mismatched artifact, an unexpected claim, or invalid model data.
    pub fn load_retained(
        artifact: &[u8],
        expected_claim: Option<&str>,
        retained: &antecedent_io::RetainedArtifactIdentity,
    ) -> Result<Self, CohortRefusal> {
        RetainedEffectModel::from_analysis_result_expecting(artifact, expected_claim, retained)
            .map(|retained| Self { retained })
    }

    /// Retain a caller-built compact linear model whose response declares a conditional
    /// treatment contrast. The model is a declaration, so its sources are never native, and
    /// it is the one route that carries a coefficient covariance.
    ///
    /// # Errors
    /// A response that is not a declared contrast.
    pub fn from_compact_export(export: &CompactExport) -> Result<Self, CohortRefusal> {
        RetainedEffectModel::from_compact_export(export).map(|retained| Self { retained })
    }

    /// The retained model.
    #[must_use]
    pub fn retained(&self) -> &RetainedEffectModel {
        &self.retained
    }

    /// Identity of the parent claim this model was retained from.
    #[must_use]
    pub fn parent_claim(&self) -> &str {
        &self.retained.parent().claim_id
    }

    /// Feature names a cohort must supply exactly.
    #[must_use]
    pub fn features(&self) -> Vec<String> {
        self.retained.feature_names()
    }

    /// Bind `cohort`, check support and issue the cohort-mean contrast source.
    ///
    /// `outcome_units` label the original outcome scale; nothing is converted.
    ///
    /// # Errors
    /// Missing or outside support, a feature-schema, unit, population or contrast mismatch,
    /// an undeclared population shift, or missing support for the exact publication; each refusal names the declaration or evidence
    /// that would support the request.
    pub fn decision_source(
        &self,
        cohort: &CohortBinding,
        outcome_units: &str,
        options: &CohortOptions,
        ctx: &ExecutionContext,
    ) -> Result<CohortDecisionSource, CohortRefusal> {
        let entry = "antecedent.analysis.cohort_decision.FittedEffectModel.decision_source";
        let cell = if options.shift.is_some() {
            ProgramCell::CohortDeclaredShift
        } else {
            ProgramCell::CohortMeanContrast
        };
        let (_, publication) = enter_family(
            ctx,
            cell,
            entry,
            rendered_question(
                "antecedent.cohort_decision.source.v1",
                &[&self.retained, cohort, &outcome_units, options],
            ),
        )
        .map_err(|refusal| CohortRefusal {
            code: refusal.code(),
            detail: antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED,
            subject: refusal.to_string(),
            remedy: "Use a cohort source route with current scientific evidence.",
        })?;
        publication.finish(CohortDecisionSource::build_kernel(
            &self.retained,
            cohort,
            outcome_units,
            options,
            ctx,
        ))
    }
}

/// Consume an exported source under the identity (and optionally the parent, population,
/// units, contrast and cohort) the caller retained, replaying every number.
///
/// # Errors
/// Any changed field, even when the container was resealed, and any differing expectation.
pub fn consume_cohort_decision_source(
    bytes: &[u8],
    expectation: &CohortExpectation,
) -> Result<CohortDecisionSource, CohortRefusal> {
    CohortDecisionSource::consume(bytes, expectation)
}

/// Evaluate `contract` on one cohort-mean source under `policy`.
///
/// Exact only for an affine utility of the source's coordinate; the existing evaluator
/// refuses everything else.
///
/// # Errors
/// An invalid contract, a refused action under `RequireAllActions`, and any refusal of the
/// underlying evaluator.
pub fn evaluate_cohort_decision(
    contract: &DecisionContract,
    source: &CohortDecisionSource,
    policy: &SupportPolicy,
) -> Result<SupportedDecision, BoundaryError> {
    let publication = crate::analysis::supplied_terminal::enter_family_unscoped(
        ProgramCell::SupportedInputDecision,
        "evaluate_cohort_decision",
        rendered_question("antecedent.cohort_decision.evaluate.v1", &[contract, source, policy]),
    )
    .map_err(|refusal| {
        BoundaryError::Artifact(antecedent_io::IoError::Refused {
            code: refusal.code(),
            message: refusal.to_string(),
        })
    })?;
    publication.finish(evaluate_cohort_decision_within(contract, source, *policy))
}

/// [`evaluate_cohort_decision`] inside a program that already entered its family.
pub(crate) fn evaluate_cohort_decision_within(
    contract: &DecisionContract,
    source: &CohortDecisionSource,
    policy: SupportPolicy,
) -> Result<SupportedDecision, BoundaryError> {
    let input = cohort_decision_input("cohort_decision", source, TrustRequirement::Unrestricted)?;
    evaluate_with_support(contract, &[input], &policy)
}

pub use antecedent_estimate::cohort_linear_effect::{
    CohortIntervalRefusal, CohortMeanInterval, NativeCohortFit, NativeFitRows, NativeFitSize,
    declared_export_refusal,
};
pub use antecedent_io::measured_inference::MeasuredInference;
pub use antecedent_io::measured_inference::cohort_interval::CohortIntervalArtifactWire;

/// Fit the linear conditional effect natively (OLS of the outcome on the declared basis
/// and its treatment interaction, HC3 covariance), retaining the rows so a consumer can
/// replay the fit.
///
/// # Errors
/// A refused fit: mismatched columns, too few rows, a singular design or a row of
/// leverage one.
pub fn fit_cohort_effect(
    outcome: &[f64],
    treatment: &[f64],
    features: &[&[f64]],
    response: &antecedent_io::quantity_wire::ScientificQuantityWire,
    feature_quantities: &[antecedent_io::quantity_wire::ScientificQuantityWire],
) -> Result<NativeCohortFit, antecedent_estimate::EstimationError> {
    let plan = super::execute::Study::compile_native_cohort_fit(
        outcome,
        treatment,
        features,
        response,
        feature_quantities,
    )?;
    plan.execute(&ExecutionContext::production(0, 1)).map(|run| run.fit)
}

/// The measured interval of `source`'s cohort mean: the Student-t interval of a native
/// fit, bound to a currently attesting coverage record, or a typed refusal.
///
/// # Errors
/// A source not built from `native`, a shifted cohort, a `not_measured` level or fit size
/// (no attesting record), or a changed artifact.
///
/// The interval is computed outside the causal compiler. The compiled `CohortMeanInterval`
/// program family runs the same measured consumer:
/// [`Study::compile_cohort_interval`](crate::analysis::execute::Study::compile_cohort_interval)
/// then `execute(ctx)`, whose run carries this measured inference unchanged.
#[deprecated(
    since = "3.1.0",
    note = "computes the cohort-mean interval outside the causal compiler; use Study::compile_cohort_interval(native, source, level)?.execute(ctx), which runs the same measured consumer and returns this measured inference in MeasuredIntervalRun::measured"
)]
pub fn measured_cohort_interval(
    native: &NativeCohortFit,
    source: &CohortDecisionSource,
    level: f64,
    ctx: &ExecutionContext,
) -> Result<MeasuredInference, antecedent_io::IoError> {
    measure_cohort_interval(native, source, level, ctx)
}

/// The measured interval of `source`'s cohort mean: both retained artifacts encoded and
/// replayed by the native measured consumer. The deprecated direct entry and the compiled
/// `CohortMeanInterval` family both run it.
pub(crate) fn measure_cohort_interval(
    native: &NativeCohortFit,
    source: &CohortDecisionSource,
    level: f64,
    ctx: &ExecutionContext,
) -> Result<MeasuredInference, antecedent_io::IoError> {
    let bytes = CohortIntervalArtifactWire::encode(native, source, level)?;
    CohortIntervalArtifactWire::measure_kernel(&bytes, ctx)
}

#[cfg(test)]
mod retained_model_tests {
    use super::*;

    #[test]
    fn cohort_load_retained_binds_before_decode() {
        let bytes = b"malformed artifact";
        let expected = antecedent_io::RetainedArtifactIdentity::of_bytes(b"independently saved");
        let refused = FittedEffectModel::load_retained(bytes, Some("other claim"), &expected)
            .expect_err("the original bytes must bind first");
        assert!(refused.to_string().contains("retained artifact identity"), "{refused}");

        let matching = antecedent_io::RetainedArtifactIdentity::of_bytes(bytes);
        assert_eq!(
            FittedEffectModel::load_retained(bytes, None, &matching),
            FittedEffectModel::load(bytes),
        );
    }
}
