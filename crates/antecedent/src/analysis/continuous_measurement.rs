//! Continuous classical measurement error through a prepared measurement
//! model: regression calibration and SIMEX for linear and logistic outcome
//! models, with the error in the treatment, a covariate or the outcome.
//!
//! [`PreparedMeasurementModel::estimate_continuous`] re-runs the prepare
//! checks of the linear adjusted effect (construct, binding, structure,
//! representation) on the prepared model, then forms the correction of
//! `antecedent_estimate::measurement::continuous`. A logistic outcome model
//! enters through this entry point only: the nonlinear outcome model
//! operation stays refused by
//! [`PreparedMeasurementModel::check_operation`], and the route card names
//! this entry point as the next attempt.
//!
//! The result is uncalibrated: a point and a standard error (delta method for
//! linear calibration, a bootstrap of the whole procedure for logistic
//! calibration and SIMEX), no interval. There is no artifact layout for it:
//! [`ContinuousMeasurementEstimate::export`] refuses rather than write a
//! format no consumer can replay.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::analysis::supplied_identity::{Canonical, Declaration, encoded, unencodable, variant};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use antecedent_contract::measurement::MeasurementOperation;
use antecedent_core::ExecutionContext;
use antecedent_core::measurement_model::{
    CorrectedFunctionalRecord, MeasurementInference, MeasurementModel, ParameterUncertainty,
};
pub use antecedent_estimate::measurement::continuous::{
    ContinuousCorrectionSpec, ContinuousCorrectionSummary, ContinuousMethodKind,
    CorrectedContinuousEffect, CorrectionMethod, DEFAULT_BOOTSTRAP_REPLICATES, ErrorLocation,
    MAX_BOOTSTRAP_REPLICATES, MIN_BOOTSTRAP_REPLICATES, OutcomeLink,
    SUPPLY_REPLICATES_OR_VALIDATION, SimexExtrapolant, SimexFit, USE_BINARY_MISCLASSIFICATION,
};
use antecedent_estimate::measurement::{
    ContinuousErrorData, DataBinding, MeasurementError, correct_continuous_error,
};

use super::measurement_model::{
    MeasurementAnalysisBinding, MeasurementModelRefusal, PreparedMeasurementModel,
};

/// The data and the question of one continuous correction.
///
/// The design is `(1, regressor, covariates)`. With the error in the
/// treatment or a covariate, `regressor` is the error-prone column; with the
/// error in the outcome, `regressor` is the error-free treatment and `outcome`
/// is the error-prone column. When `replicate_values` is given, the
/// error-prone column is the row means of the replicates (a supplied column
/// may be left empty and must otherwise equal them).
#[derive(Clone, Debug, PartialEq)]
pub struct ContinuousErrorInput {
    /// Outcome.
    pub outcome: Vec<f64>,
    /// Regressor at coefficient index 1.
    pub regressor: Vec<f64>,
    /// Error-free covariates, column-major `n x covariate_count`.
    pub covariates: Vec<f64>,
    /// Number of covariate columns.
    pub covariate_count: usize,
    /// Every row's measurements of the error-prone column, back to back.
    pub replicate_values: Option<Vec<f64>>,
    /// Measurements averaged into each row of the error-prone column.
    pub replicate_counts: Option<Vec<u32>>,
    /// Location, link, method, bootstrap replicates and seed.
    pub spec: ContinuousCorrectionSpec,
}

/// A continuous correction bound to its model.
#[derive(Clone, Debug)]
pub struct ContinuousMeasurementEstimate {
    model: MeasurementModel,
    binding: MeasurementAnalysisBinding,
    effect: CorrectedContinuousEffect,
}

fn refusal_of(error: &MeasurementError) -> MeasurementModelRefusal {
    let remedy = match error.detail {
        antecedent_core::reason_details::measurement_model::ERROR_VARIANCE_NOT_IDENTIFIED
        | antecedent_core::reason_details::measurement_model::INSUFFICIENT_REPLICATES => {
            Some(SUPPLY_REPLICATES_OR_VALIDATION.sentence().to_owned())
        }
        antecedent_core::reason_details::measurement_model::BINARY_OUTCOME_CONTINUOUS_ERROR => {
            Some(USE_BINARY_MISCLASSIFICATION.sentence().to_owned())
        }
        _ => None,
    };
    MeasurementModelRefusal {
        code: error.code,
        detail: error.detail.to_owned(),
        message: error.message.clone(),
        remedy,
    }
}

impl PreparedMeasurementModel {
    /// Correct one coefficient for classical additive error in a continuous
    /// column of `input`.
    ///
    /// The prepare checks of the linear adjusted effect run again on this
    /// model and binding (for a logit link too: the corrected logistic
    /// coefficient enters through this entry point and nowhere else), then
    /// the estimator checks the binding, the declared structure, that the
    /// route identifies an error variance (classical or repeated) and the
    /// columns.
    ///
    /// # Errors
    /// The contract refusal of the linear adjusted effect; the estimator's
    /// coded refusals, among them `measurement_not_identified` when the error
    /// variance is not identified (remedy: supply replicates or a validation
    /// sample), `route_not_supported` for a logit outcome model with the
    /// error in the outcome (remedy: the binary misclassification route), an
    /// implied reliability at or below the floor, a bootstrap that cannot be
    /// funded or is unstable; or cancellation.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "preserve the established public signature that takes the input by value"
    )]
    pub fn estimate_continuous(
        &self,
        input: ContinuousErrorInput,
        ctx: &ExecutionContext,
    ) -> Result<ContinuousMeasurementEstimate, MeasurementModelRefusal> {
        if ctx.cancellation.is_cancelled() {
            return Err(refusal_of(&MeasurementError {
                code: antecedent_core::reason_code!("cancelled_no_claim"),
                detail: antecedent_core::reason_details::measurement_model::CANCELLED,
                message: "cancelled before a corrected functional was formed; this is not a verdict on the data"
                    .to_owned(),
            }));
        }
        self.check_operation(MeasurementOperation::LinearAdjustedEffect)?;
        let correction = (&input.spec.location, &input.spec.method);
        let cell = match correction {
            (ErrorLocation::Outcome, _) => ProgramCell::ContinuousOutcomeError,
            (_, CorrectionMethod::RegressionCalibration) => {
                ProgramCell::ContinuousRegressionCalibration
            }
            (_, CorrectionMethod::Simex { .. }) => ProgramCell::ContinuousSimex,
        };
        let question = encoded("PreparedMeasurementModel::estimate_continuous", || {
            continuous_question(&self.model().identities().model, self.binding(), &input)
        })
        .map_err(|error| MeasurementModelRefusal {
            code: antecedent_core::reason_code!("route_not_supported"),
            detail: antecedent_core::reason_details::measurement_model::ROUTE_MISMATCH.to_owned(),
            message: error.to_string(),
            remedy: None,
        })?;
        let (scoped, publication) =
            enter_family(ctx, cell, "PreparedMeasurementModel::estimate_continuous", question)
                .map_err(MeasurementModelRefusal::from_support)?;
        let binding = self.binding();
        // The data are in the model's coordinates, as for `estimate`.
        let data_binding = DataBinding {
            population_id: binding.population_id.clone(),
            regime_id: binding.regime_id.clone(),
            arm_id: binding.arm_id.clone(),
            representation: self.model().representation.clone(),
        };
        let data = ContinuousErrorData {
            outcome: &input.outcome,
            regressor: &input.regressor,
            covariates: &input.covariates,
            covariate_count: input.covariate_count,
            replicate_values: input.replicate_values.as_deref(),
            replicate_counts: input.replicate_counts.as_deref(),
        };
        let effect =
            correct_continuous_error(self.model(), &data_binding, &data, &input.spec, &scoped)
                .map_err(|error| refusal_of(&error))?;
        publication.finish(Ok(ContinuousMeasurementEstimate {
            model: self.model().clone(),
            binding: binding.clone(),
            effect,
        }))
    }
}

/// The identity of one continuous correction: the model by its semantic identity, the analysis
/// binding, and every column and field of the input.
fn continuous_question(
    model: &antecedent_core::SemanticDigest,
    binding: &MeasurementAnalysisBinding,
    input: &ContinuousErrorInput,
) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.measurement.continuous_correction.v2");
    d.field("model", model)
        .field("binding", &BindingIdentity(binding))
        .field("outcome", &input.outcome)
        .field("regressor", &input.regressor)
        .field("covariates", &input.covariates)
        .field("covariate_count", &input.covariate_count)
        .field("replicate_values", &input.replicate_values)
        .field("replicate_counts", &input.replicate_counts)
        .field("spec", &SpecIdentity(&input.spec));
    d.finish()
}

fn write_representation(
    out: &mut antecedent_core::CanonicalWriter,
    representation: &antecedent_core::measurement_model::RepresentationVersion,
) {
    out.text(&representation.coordinate_system_id).word(u64::from(representation.version));
}

struct BindingIdentity<'a>(&'a MeasurementAnalysisBinding);

impl Canonical for BindingIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        use antecedent_core::measurement_model::{ErrorStructure, MappingSemantics};
        let binding = self.0;
        out.text(&binding.construct_id)
            .text(&binding.population_id)
            .text(&binding.regime_id)
            .opt_text(binding.arm_id.as_deref());
        write_representation(out, &binding.representation);
        match &binding.representation_mapping {
            Some(mapping) => {
                out.word(1);
                write_representation(out, &mapping.from);
                write_representation(out, &mapping.to);
                out.text(&mapping.mapping_id);
                match &mapping.semantics {
                    MappingSemantics::CoordinateRelabeling => {
                        variant(out, "coordinate_relabeling");
                    }
                    MappingSemantics::InterventionPreserving { evidence_id } => {
                        variant(out, "intervention_preserving").text(evidence_id);
                    }
                    _ => unencodable(out, "representation mapping semantics"),
                }
            }
            None => {
                out.word(0);
            }
        }
        match binding.assumed_structure {
            ErrorStructure::NonDifferential => {
                variant(out, "non_differential");
            }
            ErrorStructure::Differential(axis) => {
                variant(out, "differential").text(axis.as_str());
            }
            _ => unencodable(out, "measurement error structure"),
        }
    }
}

struct SpecIdentity<'a>(&'a ContinuousCorrectionSpec);

impl Canonical for SpecIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        let spec = self.0;
        match spec.location {
            ErrorLocation::Treatment => {
                variant(out, "treatment");
            }
            ErrorLocation::Covariate { treatment_column } => {
                variant(out, "covariate").word(treatment_column as u64);
            }
            ErrorLocation::Outcome => {
                variant(out, "outcome");
            }
        }
        out.text(spec.link.as_str());
        match &spec.method {
            CorrectionMethod::RegressionCalibration => {
                variant(out, "regression_calibration");
            }
            CorrectionMethod::Simex { lambdas, replicates, extrapolant } => {
                variant(out, "simex").reals(lambdas).word(u64::from(*replicates)).text(
                    match extrapolant {
                        SimexExtrapolant::Linear => "linear",
                        SimexExtrapolant::Quadratic => "quadratic",
                        SimexExtrapolant::Rational => "rational",
                        SimexExtrapolant::Automatic => "automatic",
                    },
                );
            }
        }
        out.word(u64::from(spec.bootstrap_replicates)).word(spec.seed);
    }
}

impl ContinuousMeasurementEstimate {
    /// The corrected coefficient, bound to the model identity.
    #[must_use]
    pub const fn record(&self) -> &CorrectedFunctionalRecord {
        &self.effect.record
    }

    /// The estimator's full result: coefficients, SIMEX path, bootstrap
    /// estimates and summary.
    #[must_use]
    pub const fn effect(&self) -> &CorrectedContinuousEffect {
        &self.effect
    }

    /// What the correction used: method, link, location, error variance,
    /// reliability and bootstrap replicates.
    #[must_use]
    pub const fn summary(&self) -> &ContinuousCorrectionSummary {
        &self.effect.summary
    }

    /// The model the result is bound to.
    #[must_use]
    pub const fn model(&self) -> &MeasurementModel {
        &self.model
    }

    /// The analysis binding the model was checked against.
    #[must_use]
    pub const fn binding(&self) -> &MeasurementAnalysisBinding {
        &self.binding
    }

    /// The corrected point value of the treatment coefficient.
    #[must_use]
    pub const fn point(&self) -> f64 {
        self.effect.record.point
    }

    /// The uncorrected value of the same coefficient.
    #[must_use]
    pub const fn naive_point(&self) -> Option<f64> {
        self.effect.record.naive_point
    }

    /// The uncalibrated standard error.
    #[must_use]
    pub const fn standard_error(&self) -> Option<f64> {
        self.effect.record.standard_error
    }

    /// What the uncertainty means.
    #[must_use]
    pub const fn inference(&self) -> MeasurementInference {
        self.effect.record.inference
    }

    /// Whether the measurement parameters' uncertainty is in the variance.
    #[must_use]
    pub const fn parameter_uncertainty(&self) -> ParameterUncertainty {
        self.effect.record.parameter_uncertainty
    }

    /// The interval of the corrected coefficient at `level`.
    ///
    /// # Errors
    /// The estimate's refusal for a record without a standard error, or a level outside `(0, 1)`.
    pub fn interval(&self, level: f64) -> Result<(f64, f64), MeasurementModelRefusal> {
        antecedent_estimate::measurement::corrected_functional_interval(&self.effect.record, level)
            .map_err(|error| refusal_of(&error))
    }

    /// Artifact bytes of the result.
    ///
    /// # Errors
    /// Always `route_not_supported`: the measurement-model artifact replays
    /// sufficient moments, and a bootstrap or SIMEX result has none a consumer
    /// could recompute; no layout is invented for it.
    pub fn export(&self, _artifact_id: &str) -> Result<Vec<u8>, MeasurementModelRefusal> {
        Err(MeasurementModelRefusal {
            code: antecedent_core::reason_code!("route_not_supported"),
            detail: antecedent_core::reason_details::measurement_model::CONTINUOUS_EXPORT
                .to_owned(),
            message: "a continuous measurement-error correction has no artifact layout: its \
                      bootstrap and SIMEX results carry no sufficient inputs an independent \
                      consumer could recompute"
                .to_owned(),
            remedy: None,
        })
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;
    use antecedent_core::SemanticDigest;
    use antecedent_core::measurement_model::{ErrorStructure, RepresentationVersion};

    fn binding() -> MeasurementAnalysisBinding {
        MeasurementAnalysisBinding {
            construct_id: "x".to_owned(),
            population_id: "p".to_owned(),
            regime_id: "r".to_owned(),
            arm_id: None,
            representation: RepresentationVersion {
                coordinate_system_id: "c".to_owned(),
                version: 1,
            },
            representation_mapping: None,
            assumed_structure: ErrorStructure::NonDifferential,
        }
    }

    fn input() -> ContinuousErrorInput {
        ContinuousErrorInput {
            outcome: vec![1.0, 2.0, 3.0],
            regressor: vec![0.5, 0.25, 0.125],
            covariates: Vec::new(),
            covariate_count: 0,
            replicate_values: None,
            replicate_counts: None,
            spec: ContinuousCorrectionSpec {
                location: ErrorLocation::Treatment,
                link: OutcomeLink::Identity,
                method: CorrectionMethod::RegressionCalibration,
                bootstrap_replicates: 200,
                seed: 7,
            },
        }
    }

    #[test]
    fn the_continuous_question_is_deterministic_and_binds_each_number() {
        let model = SemanticDigest::from_bytes([3; 32]);
        let base = continuous_question(&model, &binding(), &input());
        assert_eq!(base, continuous_question(&model, &binding(), &input()));
        let mut changed = input();
        changed.outcome[1] = 2.5;
        assert_ne!(base, continuous_question(&model, &binding(), &changed));
        let mut changed = input();
        changed.spec.seed = 8;
        assert_ne!(base, continuous_question(&model, &binding(), &changed));
        let other = SemanticDigest::from_bytes([4; 32]);
        assert_ne!(base, continuous_question(&other, &binding(), &input()));
    }
}
