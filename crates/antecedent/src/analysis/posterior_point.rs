//! Posterior-mean routes. Each function runs the kernel that computes that mean and
//! publishes the capability unit the kernel's namespace names.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_estimate::EstimationError;
use antecedent_estimate::categorical_treatment::CategoricalTreatmentInput;
use antecedent_estimate::categorical_treatment::CategoricalTreatmentSpec;
use antecedent_estimate::mechanism_discrepancy::MechanismSummary;
use antecedent_estimate::posterior_mean::{
    DirichletNamespace, LocalQuadraticNamespace, PosteriorRequest, ScalarNamespace, ScoreNamespace,
    categorical_treatment_posterior, covariance_entry_posterior, dirichlet_posterior_mean,
    dirichlet_supported_mean, known_variance_posterior, latent_class_effect_posterior,
    learned_continuous_score_posterior, local_quadratic_posterior, mechanism_coefficient_posterior,
    mediation_coefficient_posterior, normal_mean_posterior, score_contrast_posterior,
    smoothed_dose_score_posterior, vector_treatment_posterior,
};
use antecedent_estimate::vector_treatment::{DesignSummary, VectorTreatmentInput};
use antecedent_validate::msm_sensitivity::{MsmStratum, msm_dirichlet_posterior};

use crate::support::unit::{SupportKey, UnitId, begin_publication};

fn publish<T>(
    ctx: &ExecutionContext,
    unit: &'static str,
    entry: &'static str,
    value: Result<T, EstimationError>,
) -> Result<T, EstimationError> {
    let publication = begin_publication(Some(ctx), &SupportKey::Unit(UnitId::new(unit)), entry)?;
    publication.finish(value)
}

fn quadratic_unit(namespace: LocalQuadraticNamespace) -> &'static str {
    match namespace {
        LocalQuadraticNamespace::QuadraticDose => "estimate.quadratic_dose.bayesian",
        LocalQuadraticNamespace::DoseGrid => "estimate.dose_grid_functional.bayesian",
    }
}

fn score_unit(namespace: ScoreNamespace) -> &'static str {
    match namespace {
        ScoreNamespace::Penalized => "estimate.penalized_propensity_aipw.bayesian",
        ScoreNamespace::Clustered => "estimate.clustered_dml_aipw.bayesian",
        ScoreNamespace::BatchRetarget => "estimate.batch_retarget_covariance.bayesian",
        ScoreNamespace::LearnedContinuous => "transport.learned_continuous_trial.bayesian",
        ScoreNamespace::SmoothedDose => "transport.smoothed_dose_response.bayesian",
    }
}

fn scalar_unit(namespace: ScalarNamespace) -> &'static str {
    match namespace {
        ScalarNamespace::Refresh => "temporal.new_period_refresh.bayesian",
        ScalarNamespace::Constancy => "temporal.effect_constancy.bayesian",
        ScalarNamespace::ScenarioCovariance => "transport.shared_scenario_covariance.bayesian",
    }
}

fn dirichlet_unit(namespace: DirichletNamespace) -> &'static str {
    match namespace {
        DirichletNamespace::Decision => "decision.functionals.bayesian",
        DirichletNamespace::FunctionalInverse => "decision.functional_inverse.bayesian",
        DirichletNamespace::FiniteActionInverse => "decision.finite_action_inverse.bayesian",
        DirichletNamespace::BinaryRecovery => "recovery.binary_observation.bayesian",
        DirichletNamespace::ChainRecovery => "recovery.chain_observation.bayesian",
        DirichletNamespace::MultiSource => "transport.multi_source_limited_experiment.bayesian",
        DirichletNamespace::TwoStepTemporal => "transport.two_step_temporal.bayesian",
        DirichletNamespace::AdmgConditional => "transport.admg_conditional.bayesian",
        DirichletNamespace::InitialState => "temporal.uncertain_initial_state.bayesian",
        DirichletNamespace::Msm => "sensitivity.marginal_structural_model.bayesian",
    }
}

/// Posterior mean of the joint treatment coefficients.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn vector_treatment(
    input: &VectorTreatmentInput,
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, EstimationError> {
    publish(
        ctx,
        "estimate.vector_treatment.bayesian",
        "posterior_point::vector_treatment",
        vector_treatment_posterior(input, request),
    )
}

/// Posterior mean of the dummy-coded categorical coefficients.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn categorical_treatment(
    input: &CategoricalTreatmentInput,
    spec: &CategoricalTreatmentSpec,
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, EstimationError> {
    publish(
        ctx,
        "estimate.categorical_treatment.bayesian",
        "posterior_point::categorical_treatment",
        categorical_treatment_posterior(input, spec, request),
    )
}

/// Local-quadratic posterior mean at one dose: level and first derivative.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn local_quadratic(
    dose: &[f64],
    outcome: &[f64],
    at: f64,
    bandwidth: f64,
    request: PosteriorRequest,
    namespace: LocalQuadraticNamespace,
    ctx: &ExecutionContext,
) -> Result<(f64, f64), EstimationError> {
    publish(
        ctx,
        quadratic_unit(namespace),
        "posterior_point::local_quadratic",
        local_quadratic_posterior(dose, outcome, at, bandwidth, request, namespace),
    )
}

/// Dirichlet posterior mean of a finite weight table.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn dirichlet_mean(
    weights: &[f64],
    request: PosteriorRequest,
    namespace: DirichletNamespace,
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, EstimationError> {
    publish(
        ctx,
        dirichlet_unit(namespace),
        "posterior_point::dirichlet_mean",
        dirichlet_posterior_mean(weights, request, namespace),
    )
}

/// Dirichlet posterior mean that leaves structural zeros at zero.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn dirichlet_supported(
    probabilities: &[f64],
    request: PosteriorRequest,
    namespace: DirichletNamespace,
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, EstimationError> {
    publish(
        ctx,
        dirichlet_unit(namespace),
        "posterior_point::dirichlet_supported",
        dirichlet_supported_mean(probabilities, request, namespace),
    )
}

/// Posterior mean of an observed sample.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn normal_mean(
    values: &[f64],
    request: PosteriorRequest,
    namespace: ScalarNamespace,
    ctx: &ExecutionContext,
) -> Result<f64, EstimationError> {
    publish(
        ctx,
        scalar_unit(namespace),
        "posterior_point::normal_mean",
        normal_mean_posterior(values, request, namespace),
    )
}

/// Posterior mean of one contrast whose sampling variance is known.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn known_variance(
    point: f64,
    variance: f64,
    request: PosteriorRequest,
    namespace: ScalarNamespace,
    ctx: &ExecutionContext,
) -> Result<f64, EstimationError> {
    publish(
        ctx,
        scalar_unit(namespace),
        "posterior_point::known_variance",
        known_variance_posterior(point, variance, request, namespace),
    )
}

/// Posterior mean of covariance entries.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn covariance_entries(
    entries: &[f64],
    sampling_variances: &[f64],
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, EstimationError> {
    publish(
        ctx,
        "transport.shared_scenario_covariance.bayesian",
        "posterior_point::covariance_entries",
        covariance_entry_posterior(entries, sampling_variances, request),
    )
}

/// Posterior mean of a cross-fitted score contrast.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn score_contrast(
    control: &[f64],
    treated: &[f64],
    request: PosteriorRequest,
    namespace: ScoreNamespace,
    ctx: &ExecutionContext,
) -> Result<f64, EstimationError> {
    publish(
        ctx,
        score_unit(namespace),
        "posterior_point::score_contrast",
        score_contrast_posterior(control, treated, request, namespace),
    )
}

/// Posterior mean of one population's mechanism coefficients.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn mechanism_coefficients(
    summary: &MechanismSummary,
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, EstimationError> {
    publish(
        ctx,
        "sensitivity.mechanism_discrepancy.bayesian",
        "posterior_point::mechanism_coefficients",
        mechanism_coefficient_posterior(summary, request),
    )
}

/// Posterior mean of a learned-continuous score table.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn learned_continuous(
    scores: &[f64],
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<f64, EstimationError> {
    publish(
        ctx,
        "transport.learned_continuous_trial.bayesian",
        "posterior_point::learned_continuous",
        learned_continuous_score_posterior(scores, request),
    )
}

/// Posterior mean of each smoothed-dose grid point.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn smoothed_dose(
    grids: &[Vec<f64>],
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, EstimationError> {
    publish(
        ctx,
        "transport.smoothed_dose_response.bayesian",
        "posterior_point::smoothed_dose",
        smoothed_dose_score_posterior(grids, request),
    )
}

/// Posterior mean of each latent class's treatment coefficient.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn latent_class(
    designs: &[DesignSummary],
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, EstimationError> {
    publish(
        ctx,
        "estimate.latent_class_effects.bayesian",
        "posterior_point::latent_class",
        latent_class_effect_posterior(designs, request),
    )
}

/// Posterior mean of the mediator and outcome coefficient vectors.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn mediation_coefficients(
    mediator: &DesignSummary,
    outcome: &DesignSummary,
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<(Vec<f64>, Vec<f64>), EstimationError> {
    publish(
        ctx,
        "estimate.nonlinear_mediation.bayesian",
        "posterior_point::mediation_coefficients",
        mediation_coefficient_posterior(mediator, outcome, request),
    )
}

/// Posterior mean of the marginal-structural-model average treatment effect.
///
/// # Errors
/// The kernel's refusals, or the route's support refusal.
pub fn marginal_structural_model(
    strata: &[MsmStratum],
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<f64, EstimationError> {
    publish(
        ctx,
        "sensitivity.marginal_structural_model.bayesian",
        "posterior_point::marginal_structural_model",
        msm_dirichlet_posterior(strata, request),
    )
}
