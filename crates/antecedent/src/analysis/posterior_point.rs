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

use crate::analysis::supplied_terminal::{enter_family, rendered_question};
use crate::planner::lowered::ProgramCell;
use std::fmt::Debug;

fn publish<T>(
    ctx: &ExecutionContext,
    cell: ProgramCell,
    entry: &'static str,
    inputs: &[&dyn Debug],
    value: Result<T, EstimationError>,
) -> Result<T, EstimationError> {
    let (_scoped, publication) = enter_family(ctx, cell, entry, rendered_question(entry, inputs))?;
    publication.finish(value)
}

fn quadratic_cell(namespace: LocalQuadraticNamespace) -> ProgramCell {
    match namespace {
        LocalQuadraticNamespace::QuadraticDose => ProgramCell::QuadraticDoseBayesian,
        LocalQuadraticNamespace::DoseGrid => ProgramCell::DoseGridFunctionalBayesian,
    }
}

fn score_cell(namespace: ScoreNamespace) -> ProgramCell {
    match namespace {
        ScoreNamespace::Penalized => ProgramCell::PenalizedPropensityAipwBayesian,
        ScoreNamespace::Clustered => ProgramCell::ClusteredDmlAipwBayesian,
        ScoreNamespace::BatchRetarget => ProgramCell::BatchRetargetCovarianceBayesian,
        ScoreNamespace::LearnedContinuous => ProgramCell::LearnedContinuousTrialBayesian,
        ScoreNamespace::SmoothedDose => ProgramCell::SmoothedDoseResponseBayesian,
    }
}

fn scalar_cell(namespace: ScalarNamespace) -> ProgramCell {
    match namespace {
        ScalarNamespace::Refresh => ProgramCell::NewPeriodRefreshBayesian,
        ScalarNamespace::Constancy => ProgramCell::EffectConstancyBayesian,
        ScalarNamespace::ScenarioCovariance => ProgramCell::SharedScenarioCovarianceBayesian,
    }
}

fn dirichlet_cell(namespace: DirichletNamespace) -> ProgramCell {
    match namespace {
        DirichletNamespace::Decision => ProgramCell::DecisionFunctionalsBayesian,
        DirichletNamespace::FunctionalInverse => ProgramCell::FunctionalInverseBayesian,
        DirichletNamespace::FiniteActionInverse => ProgramCell::FiniteActionInverseBayesian,
        DirichletNamespace::BinaryRecovery => ProgramCell::BinaryObservationRecoveryBayesian,
        DirichletNamespace::ChainRecovery => ProgramCell::ChainObservationRecoveryBayesian,
        DirichletNamespace::MultiSource => ProgramCell::MultiSourceLimitedExperimentBayesian,
        DirichletNamespace::TwoStepTemporal => ProgramCell::TwoStepTemporalBayesian,
        DirichletNamespace::AdmgConditional => ProgramCell::AdmgConditionalBayesian,
        DirichletNamespace::InitialState => ProgramCell::UncertainInitialStateBayesian,
        DirichletNamespace::Msm => ProgramCell::MarginalStructuralModelBayesian,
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
        ProgramCell::VectorTreatmentBayesian,
        "posterior_point::vector_treatment",
        &[input, &request],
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
        ProgramCell::CategoricalTreatmentBayesian,
        "posterior_point::categorical_treatment",
        &[input, spec, &request],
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
        quadratic_cell(namespace),
        "posterior_point::local_quadratic",
        &[&dose, &outcome, &at, &bandwidth, &request, &namespace],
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
        dirichlet_cell(namespace),
        "posterior_point::dirichlet_mean",
        &[&weights, &request, &namespace],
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
        dirichlet_cell(namespace),
        "posterior_point::dirichlet_supported",
        &[&probabilities, &request, &namespace],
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
        scalar_cell(namespace),
        "posterior_point::normal_mean",
        &[&values, &request, &namespace],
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
        scalar_cell(namespace),
        "posterior_point::known_variance",
        &[&point, &variance, &request, &namespace],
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
        ProgramCell::SharedScenarioCovarianceBayesian,
        "posterior_point::covariance_entries",
        &[&entries, &sampling_variances, &request],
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
        score_cell(namespace),
        "posterior_point::score_contrast",
        &[&control, &treated, &request, &namespace],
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
        ProgramCell::MechanismDiscrepancyBayesian,
        "posterior_point::mechanism_coefficients",
        &[summary, &request],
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
        ProgramCell::LearnedContinuousTrialBayesian,
        "posterior_point::learned_continuous",
        &[&scores, &request],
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
        ProgramCell::SmoothedDoseResponseBayesian,
        "posterior_point::smoothed_dose",
        &[&grids, &request],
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
        ProgramCell::LatentClassEffectsBayesian,
        "posterior_point::latent_class",
        &[&designs, &request],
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
        ProgramCell::NonlinearMediationBayesian,
        "posterior_point::mediation_coefficients",
        &[mediator, outcome, &request],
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
        ProgramCell::MarginalStructuralModelBayesian,
        "posterior_point::marginal_structural_model",
        &[&strata, &request],
        msm_dirichlet_posterior(strata, request),
    )
}
