//! Posterior-mean routes. Each function runs the kernel that computes that mean and
//! publishes the capability unit the kernel's namespace names.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_estimate::EstimationError;
pub use antecedent_estimate::categorical_treatment::{
    CategoricalTreatmentInput, CategoricalTreatmentSpec, LevelScale, MonotonicityDirection,
};
use antecedent_estimate::mechanism_discrepancy::MechanismSummary;
pub use antecedent_estimate::posterior_mean::{
    DirichletNamespace, LocalQuadraticNamespace, PosteriorRequest, ScalarNamespace, ScoreNamespace,
};
use antecedent_estimate::posterior_mean::{
    categorical_treatment_posterior, covariance_entry_posterior, dirichlet_posterior_mean,
    dirichlet_supported_mean, known_variance_posterior, latent_class_effect_posterior,
    learned_continuous_score_posterior, local_quadratic_posterior, mechanism_coefficient_posterior,
    mediation_coefficient_posterior, normal_mean_posterior, score_contrast_posterior,
    smoothed_dose_score_posterior, vector_treatment_posterior,
};
pub use antecedent_estimate::vector_treatment::{DesignSummary, VectorTreatmentInput};
use antecedent_validate::msm_sensitivity::{MsmStratum, msm_dirichlet_posterior};

use crate::analysis::supplied_identity::{Canonical, Declaration};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use antecedent_core::CanonicalWriter;
pub use antecedent_estimate::vector_treatment::{NamedColumn, TreatmentColumn};

fn publish<T>(
    ctx: &ExecutionContext,
    cell: ProgramCell,
    entry: &'static str,
    question: [u8; 32],
    value: Result<T, EstimationError>,
) -> Result<T, EstimationError> {
    let (_scoped, publication) = enter_family(ctx, cell, entry, question)?;
    publication.finish(value)
}

fn declaration(entry: &str) -> Declaration {
    Declaration::new(&format!("{entry}.v2"))
}

/// A posterior request, by variant and scale.
struct Request(PosteriorRequest);

impl Canonical for Request {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self.0 {
            PosteriorRequest::IndependentNormal { scale } => {
                out.text("independent_normal").real(scale);
            }
            PosteriorRequest::MappedCoefficient => {
                out.text("mapped_coefficient");
            }
            PosteriorRequest::ExternalPower => {
                out.text("external_power");
            }
            PosteriorRequest::CredibleBand => {
                out.text("credible_band");
            }
        }
    }
}

fn quadratic_label(namespace: LocalQuadraticNamespace) -> &'static str {
    match namespace {
        LocalQuadraticNamespace::QuadraticDose => "quadratic_dose",
        LocalQuadraticNamespace::DoseGrid => "dose_grid",
    }
}

fn score_label(namespace: ScoreNamespace) -> &'static str {
    match namespace {
        ScoreNamespace::Penalized => "penalized",
        ScoreNamespace::Clustered => "clustered",
        ScoreNamespace::BatchRetarget => "batch_retarget",
        ScoreNamespace::LearnedContinuous => "learned_continuous",
        ScoreNamespace::SmoothedDose => "smoothed_dose",
    }
}

fn scalar_label(namespace: ScalarNamespace) -> &'static str {
    match namespace {
        ScalarNamespace::Refresh => "refresh",
        ScalarNamespace::Constancy => "constancy",
        ScalarNamespace::ScenarioCovariance => "scenario_covariance",
    }
}

fn dirichlet_label(namespace: DirichletNamespace) -> &'static str {
    match namespace {
        DirichletNamespace::Decision => "decision",
        DirichletNamespace::FunctionalInverse => "functional_inverse",
        DirichletNamespace::FiniteActionInverse => "finite_action_inverse",
        DirichletNamespace::BinaryRecovery => "binary_recovery",
        DirichletNamespace::ChainRecovery => "chain_recovery",
        DirichletNamespace::MultiSource => "multi_source",
        DirichletNamespace::TwoStepTemporal => "two_step_temporal",
        DirichletNamespace::AdmgConditional => "admg_conditional",
        DirichletNamespace::InitialState => "initial_state",
        DirichletNamespace::Msm => "msm",
    }
}

/// Named columns, each by its name and every value.
struct Columns<'a>(&'a [NamedColumn<'a>]);

impl Canonical for Columns<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.word(self.0.len() as u64);
        for column in self.0 {
            out.text(&column.name).reals(&column.values);
        }
    }
}

/// Treatment columns: name, values, adjustment set and snapshot of each.
struct Treatments<'a>(&'a [TreatmentColumn<'a>]);

impl Canonical for Treatments<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.word(self.0.len() as u64);
        for column in self.0 {
            out.text(&column.name).reals(&column.values);
            out.word(column.adjustment_set.len() as u64);
            for name in &column.adjustment_set {
                out.text(name);
            }
            out.text(&column.row_snapshot);
        }
    }
}

/// A design summary's sufficient statistics.
struct Design<'a>(&'a DesignSummary);

impl Canonical for Design<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.word(self.0.n_rows as u64).word(self.0.first_treatment as u64);
        out.reals(&self.0.gram).reals(&self.0.xty).real(self.0.rss);
    }
}

/// A mechanism summary: label, measurement contract and sufficient statistics.
struct Mechanism<'a>(&'a MechanismSummary);

impl Canonical for Mechanism<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        let summary = self.0;
        out.text(&summary.label);
        out.text(&summary.measurement.node)
            .text(&summary.measurement.node_unit)
            .text(&summary.measurement.protocol_id);
        out.word(summary.measurement.parents.len() as u64);
        for parent in &summary.measurement.parents {
            out.text(&parent.name).text(&parent.unit);
        }
        out.word(summary.n as u64);
        out.reals(&summary.xtx).reals(&summary.xty).real(summary.yty);
    }
}

/// Strata: mass, propensity and both outcome laws of each.
struct Strata<'a>(&'a [MsmStratum]);

impl Canonical for Strata<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.word(self.0.len() as u64);
        for stratum in self.0 {
            out.real(stratum.mass).real(stratum.propensity);
            out.reals(&stratum.treated.values).reals(&stratum.treated.probabilities);
            out.reals(&stratum.control.values).reals(&stratum.control.probabilities);
        }
    }
}

fn vector_treatment_question(input: &VectorTreatmentInput, request: PosteriorRequest) -> [u8; 32] {
    let mut d = declaration("posterior_point::vector_treatment");
    d.field("outcome", &*input.outcome)
        .field("row_snapshot", &*input.row_snapshot)
        .field("adjustment", &Columns(&input.adjustment))
        .field("treatments", &Treatments(&input.treatments))
        .field("request", &Request(request));
    d.finish()
}

fn categorical_treatment_question(
    input: &CategoricalTreatmentInput,
    spec: &CategoricalTreatmentSpec,
    request: PosteriorRequest,
) -> [u8; 32] {
    let mut d = declaration("posterior_point::categorical_treatment");
    d.field("outcome", &*input.outcome)
        .field("row_snapshot", &*input.row_snapshot)
        .field("adjustment", &Columns(&input.adjustment))
        .field("levels", &*input.levels)
        .field("declared_levels", &spec.declared_levels)
        .field(
            "scale",
            match spec.scale {
                LevelScale::Unordered => "unordered",
                LevelScale::Ordered => "ordered",
            },
        )
        .field("reference", &spec.reference)
        .field("min_level_rows", &spec.min_level_rows)
        .field("pairwise", &spec.pairwise)
        .field(
            "monotonicity",
            match spec.monotonicity {
                None => "none",
                Some(MonotonicityDirection::NonDecreasing) => "non_decreasing",
                Some(MonotonicityDirection::NonIncreasing) => "non_increasing",
            },
        )
        .field("covariance", spec.covariance.as_str())
        .field("request", &Request(request));
    d.finish()
}

fn local_quadratic_question(
    dose: &[f64],
    outcome: &[f64],
    at: f64,
    bandwidth: f64,
    request: PosteriorRequest,
    namespace: LocalQuadraticNamespace,
) -> [u8; 32] {
    let mut d = declaration("posterior_point::local_quadratic");
    d.field("dose", dose)
        .field("outcome", outcome)
        .field("at", &at)
        .field("bandwidth", &bandwidth)
        .field("request", &Request(request))
        .field("namespace", quadratic_label(namespace));
    d.finish()
}

fn dirichlet_question(
    entry: &str,
    weights: &[f64],
    request: PosteriorRequest,
    namespace: DirichletNamespace,
) -> [u8; 32] {
    let mut d = declaration(entry);
    d.field("weights", weights)
        .field("request", &Request(request))
        .field("namespace", dirichlet_label(namespace));
    d.finish()
}

fn normal_mean_question(
    values: &[f64],
    request: PosteriorRequest,
    namespace: ScalarNamespace,
) -> [u8; 32] {
    let mut d = declaration("posterior_point::normal_mean");
    d.field("values", values)
        .field("request", &Request(request))
        .field("namespace", scalar_label(namespace));
    d.finish()
}

fn known_variance_question(
    point: f64,
    variance: f64,
    request: PosteriorRequest,
    namespace: ScalarNamespace,
) -> [u8; 32] {
    let mut d = declaration("posterior_point::known_variance");
    d.field("point", &point)
        .field("variance", &variance)
        .field("request", &Request(request))
        .field("namespace", scalar_label(namespace));
    d.finish()
}

fn covariance_entries_question(
    entries: &[f64],
    sampling_variances: &[f64],
    request: PosteriorRequest,
) -> [u8; 32] {
    let mut d = declaration("posterior_point::covariance_entries");
    d.field("entries", entries)
        .field("sampling_variances", sampling_variances)
        .field("request", &Request(request));
    d.finish()
}

fn score_contrast_question(
    control: &[f64],
    treated: &[f64],
    request: PosteriorRequest,
    namespace: ScoreNamespace,
) -> [u8; 32] {
    let mut d = declaration("posterior_point::score_contrast");
    d.field("control", control)
        .field("treated", treated)
        .field("request", &Request(request))
        .field("namespace", score_label(namespace));
    d.finish()
}

fn mechanism_coefficients_question(
    summary: &MechanismSummary,
    request: PosteriorRequest,
) -> [u8; 32] {
    let mut d = declaration("posterior_point::mechanism_coefficients");
    d.field("summary", &Mechanism(summary)).field("request", &Request(request));
    d.finish()
}

fn learned_continuous_question(scores: &[f64], request: PosteriorRequest) -> [u8; 32] {
    let mut d = declaration("posterior_point::learned_continuous");
    d.field("scores", scores).field("request", &Request(request));
    d.finish()
}

fn smoothed_dose_question(grids: &[Vec<f64>], request: PosteriorRequest) -> [u8; 32] {
    let mut d = declaration("posterior_point::smoothed_dose");
    d.field("grids", grids).field("request", &Request(request));
    d.finish()
}

struct Designs<'a>(&'a [DesignSummary]);

impl Canonical for Designs<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.word(self.0.len() as u64);
        for design in self.0 {
            Design(design).encode(out);
        }
    }
}

fn latent_class_question(designs: &[DesignSummary], request: PosteriorRequest) -> [u8; 32] {
    let mut d = declaration("posterior_point::latent_class");
    d.field("designs", &Designs(designs)).field("request", &Request(request));
    d.finish()
}

fn mediation_coefficients_question(
    mediator: &DesignSummary,
    outcome: &DesignSummary,
    request: PosteriorRequest,
) -> [u8; 32] {
    let mut d = declaration("posterior_point::mediation_coefficients");
    d.field("mediator", &Design(mediator))
        .field("outcome", &Design(outcome))
        .field("request", &Request(request));
    d.finish()
}

fn marginal_structural_model_question(
    strata: &[MsmStratum],
    request: PosteriorRequest,
) -> [u8; 32] {
    let mut d = declaration("posterior_point::marginal_structural_model");
    d.field("strata", &Strata(strata)).field("request", &Request(request));
    d.finish()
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
        vector_treatment_question(input, request),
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
        categorical_treatment_question(input, spec, request),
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
        local_quadratic_question(dose, outcome, at, bandwidth, request, namespace),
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
        dirichlet_question("posterior_point::dirichlet_mean", weights, request, namespace),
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
        dirichlet_question(
            "posterior_point::dirichlet_supported",
            probabilities,
            request,
            namespace,
        ),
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
        normal_mean_question(values, request, namespace),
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
        known_variance_question(point, variance, request, namespace),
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
        covariance_entries_question(entries, sampling_variances, request),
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
        score_contrast_question(control, treated, request, namespace),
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
        mechanism_coefficients_question(summary, request),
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
        learned_continuous_question(scores, request),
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
        smoothed_dose_question(grids, request),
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
        latent_class_question(designs, request),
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
        mediation_coefficients_question(mediator, outcome, request),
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
        marginal_structural_model_question(strata, request),
        msm_dirichlet_posterior(strata, request),
    )
}

/// Bind the inputs of [`vector_treatment`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_vector_treatment(
    input: VectorTreatmentInput<'static>,
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<Vec<f64>, EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        ProgramCell::VectorTreatmentBayesian,
        "posterior_point::vector_treatment",
        vector_treatment_question(&input, request),
        Into::into,
        move |_| vector_treatment_posterior(&input, request),
    )
}

/// Bind the inputs of [`categorical_treatment`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_categorical_treatment(
    input: CategoricalTreatmentInput<'static>,
    spec: CategoricalTreatmentSpec,
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<Vec<f64>, EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        ProgramCell::CategoricalTreatmentBayesian,
        "posterior_point::categorical_treatment",
        categorical_treatment_question(&input, &spec, request),
        Into::into,
        move |_| categorical_treatment_posterior(&input, &spec, request),
    )
}

/// Bind the inputs of [`local_quadratic`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_local_quadratic(
    dose: Vec<f64>,
    outcome: Vec<f64>,
    at: f64,
    bandwidth: f64,
    request: PosteriorRequest,
    namespace: LocalQuadraticNamespace,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<(f64, f64), EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        quadratic_cell(namespace),
        "posterior_point::local_quadratic",
        local_quadratic_question(&dose, &outcome, at, bandwidth, request, namespace),
        Into::into,
        move |_| local_quadratic_posterior(&dose, &outcome, at, bandwidth, request, namespace),
    )
}

/// Bind the inputs of [`dirichlet_mean`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_dirichlet_mean(
    weights: Vec<f64>,
    request: PosteriorRequest,
    namespace: DirichletNamespace,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<Vec<f64>, EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        dirichlet_cell(namespace),
        "posterior_point::dirichlet_mean",
        dirichlet_question("posterior_point::dirichlet_mean", &weights, request, namespace),
        Into::into,
        move |_| dirichlet_posterior_mean(&weights, request, namespace),
    )
}

/// Bind the inputs of [`dirichlet_supported`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_dirichlet_supported(
    probabilities: Vec<f64>,
    request: PosteriorRequest,
    namespace: DirichletNamespace,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<Vec<f64>, EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        dirichlet_cell(namespace),
        "posterior_point::dirichlet_supported",
        dirichlet_question(
            "posterior_point::dirichlet_supported",
            &probabilities,
            request,
            namespace,
        ),
        Into::into,
        move |_| dirichlet_supported_mean(&probabilities, request, namespace),
    )
}

/// Bind the inputs of [`normal_mean`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_normal_mean(
    values: Vec<f64>,
    request: PosteriorRequest,
    namespace: ScalarNamespace,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<f64, EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        scalar_cell(namespace),
        "posterior_point::normal_mean",
        normal_mean_question(&values, request, namespace),
        Into::into,
        move |_| normal_mean_posterior(&values, request, namespace),
    )
}

/// Bind the inputs of [`known_variance`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_known_variance(
    point: f64,
    variance: f64,
    request: PosteriorRequest,
    namespace: ScalarNamespace,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<f64, EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        scalar_cell(namespace),
        "posterior_point::known_variance",
        known_variance_question(point, variance, request, namespace),
        Into::into,
        move |_| known_variance_posterior(point, variance, request, namespace),
    )
}

/// Bind the inputs of [`covariance_entries`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_covariance_entries(
    entries: Vec<f64>,
    sampling_variances: Vec<f64>,
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<Vec<f64>, EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        ProgramCell::SharedScenarioCovarianceBayesian,
        "posterior_point::covariance_entries",
        covariance_entries_question(&entries, &sampling_variances, request),
        Into::into,
        move |_| covariance_entry_posterior(&entries, &sampling_variances, request),
    )
}

/// Bind the inputs of [`score_contrast`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_score_contrast(
    control: Vec<f64>,
    treated: Vec<f64>,
    request: PosteriorRequest,
    namespace: ScoreNamespace,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<f64, EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        score_cell(namespace),
        "posterior_point::score_contrast",
        score_contrast_question(&control, &treated, request, namespace),
        Into::into,
        move |_| score_contrast_posterior(&control, &treated, request, namespace),
    )
}

/// Bind the inputs of [`mechanism_coefficients`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_mechanism_coefficients(
    summary: MechanismSummary,
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<Vec<f64>, EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        ProgramCell::MechanismDiscrepancyBayesian,
        "posterior_point::mechanism_coefficients",
        mechanism_coefficients_question(&summary, request),
        Into::into,
        move |_| mechanism_coefficient_posterior(&summary, request),
    )
}

/// Bind the inputs of [`learned_continuous`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_learned_continuous(
    scores: Vec<f64>,
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<f64, EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        ProgramCell::LearnedContinuousTrialBayesian,
        "posterior_point::learned_continuous",
        learned_continuous_question(&scores, request),
        Into::into,
        move |_| learned_continuous_score_posterior(&scores, request),
    )
}

/// Bind the inputs of [`smoothed_dose`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_smoothed_dose(
    grids: Vec<Vec<f64>>,
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<Vec<f64>, EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        ProgramCell::SmoothedDoseResponseBayesian,
        "posterior_point::smoothed_dose",
        smoothed_dose_question(&grids, request),
        Into::into,
        move |_| smoothed_dose_score_posterior(&grids, request),
    )
}

/// Bind the inputs of [`latent_class`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_latent_class(
    designs: Vec<DesignSummary>,
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<Vec<f64>, EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        ProgramCell::LatentClassEffectsBayesian,
        "posterior_point::latent_class",
        latent_class_question(&designs, request),
        Into::into,
        move |_| latent_class_effect_posterior(&designs, request),
    )
}

/// Bind the inputs of [`mediation_coefficients`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
#[allow(
    clippy::type_complexity,
    reason = "the prepared result retains both coefficient vectors and the estimator error"
)]
pub fn prepare_mediation_coefficients(
    mediator: DesignSummary,
    outcome: DesignSummary,
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<(Vec<f64>, Vec<f64>), EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        ProgramCell::NonlinearMediationBayesian,
        "posterior_point::mediation_coefficients",
        mediation_coefficients_question(&mediator, &outcome, request),
        Into::into,
        move |_| mediation_coefficient_posterior(&mediator, &outcome, request),
    )
}

/// Bind the inputs of [`marginal_structural_model`] without computing the posterior mean.
///
/// # Errors
/// Returns the compiler's refusal if the program cannot be admitted.
pub fn prepare_marginal_structural_model(
    strata: Vec<MsmStratum>,
    request: PosteriorRequest,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<f64, EstimationError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        ProgramCell::MarginalStructuralModelBayesian,
        "posterior_point::marginal_structural_model",
        marginal_structural_model_question(&strata, request),
        Into::into,
        move |_| msm_dirichlet_posterior(&strata, request),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use antecedent_estimate::mechanism_discrepancy::{MechanismMeasurement, ParentSpec};
    use antecedent_estimate::vector_treatment::VectorCovariance;
    use antecedent_validate::msm_sensitivity::MsmOutcomeLaw;
    use std::borrow::Cow;

    const NORMAL: PosteriorRequest = PosteriorRequest::IndependentNormal { scale: 1.0 };

    fn design(rss: f64) -> DesignSummary {
        DesignSummary {
            n_rows: 10,
            first_treatment: 1,
            gram: vec![10.0, 5.0, 5.0, 5.0],
            xty: vec![3.0, 2.0],
            rss,
        }
    }

    #[test]
    fn fa7_posterior_order_and_pairing() {
        let cases: Vec<_> = (0..4).flat_map(|x| (0..4).map(move |y| (x, y))).collect();
        let pair = |i: i32| vec![1.0 + f64::from(i & 1), 1.0 + f64::from(i >> 1)];
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&(x, y)| {
                let row = |i| DesignSummary { xty: pair(i), ..design(1.0) };
                Some(latent_class_question(&[row(x), row(y)], NORMAL))
            },
        );
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&(x, y)| {
                let law = |i| MsmOutcomeLaw {
                    values: vec![0.0, 1.0 + f64::from(i & 1)],
                    probabilities: if i < 2 { vec![0.2, 0.8] } else { vec![0.8, 0.2] },
                };
                let s = MsmStratum { mass: 1.0, propensity: 0.5, treated: law(x), control: law(y) };
                Some(marginal_structural_model_question(&[s], NORMAL))
            },
        );
        for treatments in [false, true] {
            crate::identity_laws::injective(
                &cases,
                |x| *x,
                |&(x, y)| {
                    let rows = [("a", x), ("b", y)];
                    let input = VectorTreatmentInput {
                        outcome: Cow::Owned(vec![0.0, 1.0]),
                        row_snapshot: Cow::Borrowed("rows"),
                        adjustment: if treatments {
                            vec![]
                        } else {
                            rows.iter().map(|&(n, i)| NamedColumn::new(n, pair(i))).collect()
                        },
                        treatments: if treatments {
                            rows.iter()
                                .map(|&(n, i)| TreatmentColumn {
                                    name: Cow::Borrowed(n),
                                    values: Cow::Owned(pair(i)),
                                    adjustment_set: vec![],
                                    row_snapshot: Cow::Borrowed("rows"),
                                })
                                .collect()
                        } else {
                            vec![]
                        },
                    };
                    Some(vector_treatment_question(&input, NORMAL))
                },
            );
        }
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&(x, y)| {
                let parent =
                    |i| ParentSpec { name: format!("p{}", i & 1), unit: format!("u{}", i >> 1) };
                let m = MechanismSummary {
                    label: "source".into(),
                    measurement: MechanismMeasurement {
                        node: "y".into(),
                        node_unit: "mmHg".into(),
                        parents: vec![parent(x), parent(y)],
                        protocol_id: "protocol".into(),
                    },
                    n: 10,
                    xtx: vec![1.0; 9],
                    xty: vec![1.0; 3],
                    yty: 4.0,
                };
                Some(mechanism_coefficients_question(&m, NORMAL))
            },
        );
    }

    #[test]
    fn scalar_and_table_questions_are_deterministic_and_bind_every_input() {
        let base = normal_mean_question(&[1.0, 2.0], NORMAL, ScalarNamespace::Refresh);
        assert_eq!(base, normal_mean_question(&[1.0, 2.0], NORMAL, ScalarNamespace::Refresh));
        assert_ne!(base, normal_mean_question(&[1.0, 2.5], NORMAL, ScalarNamespace::Refresh));
        assert_ne!(base, normal_mean_question(&[1.0, 2.0], NORMAL, ScalarNamespace::Constancy));
        assert_ne!(
            base,
            normal_mean_question(
                &[1.0, 2.0],
                PosteriorRequest::IndependentNormal { scale: 2.0 },
                ScalarNamespace::Refresh
            )
        );
        assert_ne!(
            base,
            normal_mean_question(
                &[1.0, 2.0],
                PosteriorRequest::ExternalPower,
                ScalarNamespace::Refresh
            )
        );

        let known = known_variance_question(0.5, 0.1, NORMAL, ScalarNamespace::Constancy);
        assert_eq!(known, known_variance_question(0.5, 0.1, NORMAL, ScalarNamespace::Constancy));
        assert_ne!(known, known_variance_question(0.5, 0.2, NORMAL, ScalarNamespace::Constancy));

        let mean = dirichlet_question(
            "posterior_point::dirichlet_mean",
            &[1.0, 2.0],
            NORMAL,
            DirichletNamespace::Decision,
        );
        assert_eq!(
            mean,
            dirichlet_question(
                "posterior_point::dirichlet_mean",
                &[1.0, 2.0],
                NORMAL,
                DirichletNamespace::Decision
            )
        );
        assert_ne!(
            mean,
            dirichlet_question(
                "posterior_point::dirichlet_mean",
                &[1.0, 3.0],
                NORMAL,
                DirichletNamespace::Decision
            )
        );
        assert_ne!(
            mean,
            dirichlet_question(
                "posterior_point::dirichlet_supported",
                &[1.0, 2.0],
                NORMAL,
                DirichletNamespace::Decision
            )
        );

        let quadratic = |at: f64| {
            local_quadratic_question(
                &[0.0, 1.0],
                &[1.0, 2.0],
                at,
                0.5,
                NORMAL,
                LocalQuadraticNamespace::DoseGrid,
            )
        };
        assert_eq!(quadratic(0.5), quadratic(0.5));
        assert_ne!(quadratic(0.5), quadratic(0.6));

        let covariance = covariance_entries_question(&[1.0], &[0.1], NORMAL);
        assert_eq!(covariance, covariance_entries_question(&[1.0], &[0.1], NORMAL));
        assert_ne!(covariance, covariance_entries_question(&[1.0], &[0.2], NORMAL));

        let contrast = score_contrast_question(&[1.0], &[2.0], NORMAL, ScoreNamespace::Penalized);
        assert_eq!(
            contrast,
            score_contrast_question(&[1.0], &[2.0], NORMAL, ScoreNamespace::Penalized)
        );
        assert_ne!(
            contrast,
            score_contrast_question(&[1.0], &[2.5], NORMAL, ScoreNamespace::Penalized)
        );

        let scores = learned_continuous_question(&[1.0, 2.0], NORMAL);
        assert_eq!(scores, learned_continuous_question(&[1.0, 2.0], NORMAL));
        assert_ne!(scores, learned_continuous_question(&[1.0, 2.1], NORMAL));

        let grids = smoothed_dose_question(&[vec![1.0], vec![2.0]], NORMAL);
        assert_eq!(grids, smoothed_dose_question(&[vec![1.0], vec![2.0]], NORMAL));
        assert_ne!(grids, smoothed_dose_question(&[vec![1.0], vec![2.2]], NORMAL));
    }

    #[test]
    fn design_summary_identity_preserves_coefficient_positions() {
        // Both diagonal matrices are positive definite. Their entries and the
        // response cross-products are coordinate-indexed, not unordered sets.
        let cases: Vec<_> = (0..4).flat_map(|gram| (0..4).map(move |xty| (gram, xty))).collect();
        let design_for = |gram: i32, xty: i32| DesignSummary {
            n_rows: 10,
            first_treatment: 1,
            gram: vec![10.0 + f64::from(gram & 1), 0.0, 0.0, 5.0 + f64::from(gram >> 1)],
            xty: vec![3.0 + f64::from(xty & 1), 2.0 + f64::from(xty >> 1)],
            rss: 4.0,
        };
        crate::identity_laws::injective(
            &cases,
            |case| *case,
            |&(gram, xty)| {
                Some(mediation_coefficients_question(&design_for(gram, xty), &design(1.0), NORMAL))
            },
        );
    }

    #[test]
    fn summary_questions_are_deterministic_and_bind_every_input() {
        let classes = latent_class_question(&[design(1.0), design(2.0)], NORMAL);
        assert_eq!(classes, latent_class_question(&[design(1.0), design(2.0)], NORMAL));
        assert_ne!(classes, latent_class_question(&[design(1.0), design(2.5)], NORMAL));

        let mediation = mediation_coefficients_question(&design(1.0), &design(2.0), NORMAL);
        assert_eq!(mediation, mediation_coefficients_question(&design(1.0), &design(2.0), NORMAL));
        assert_ne!(mediation, mediation_coefficients_question(&design(1.0), &design(2.5), NORMAL));

        let law =
            |value: f64| MsmOutcomeLaw { values: vec![0.0, value], probabilities: vec![0.5, 0.5] };
        let stratum = |value: f64| MsmStratum {
            mass: 1.0,
            propensity: 0.5,
            treated: law(value),
            control: law(0.5),
        };
        let strata = marginal_structural_model_question(&[stratum(1.0)], NORMAL);
        assert_eq!(strata, marginal_structural_model_question(&[stratum(1.0)], NORMAL));
        assert_ne!(strata, marginal_structural_model_question(&[stratum(1.5)], NORMAL));

        let mechanism = |yty: f64| MechanismSummary {
            label: "source".into(),
            measurement: MechanismMeasurement {
                node: "y".into(),
                node_unit: "mmHg".into(),
                parents: vec![ParentSpec { name: "x".into(), unit: "years".into() }],
                protocol_id: "protocol".into(),
            },
            n: 10,
            xtx: vec![10.0, 5.0, 5.0, 5.0],
            xty: vec![3.0, 2.0],
            yty,
        };
        let summary = mechanism_coefficients_question(&mechanism(4.0), NORMAL);
        assert_eq!(summary, mechanism_coefficients_question(&mechanism(4.0), NORMAL));
        assert_ne!(summary, mechanism_coefficients_question(&mechanism(4.5), NORMAL));
    }

    #[test]
    fn treatment_questions_are_deterministic_and_bind_every_input() {
        let vector = |outcome: f64, name: &'static str| VectorTreatmentInput {
            outcome: Cow::Owned(vec![outcome, 1.0]),
            row_snapshot: Cow::Borrowed("snapshot"),
            adjustment: vec![NamedColumn::new("z", vec![0.0, 1.0])],
            treatments: vec![TreatmentColumn {
                name: Cow::Borrowed(name),
                values: Cow::Owned(vec![0.0, 1.0]),
                adjustment_set: vec![Cow::Borrowed("z")],
                row_snapshot: Cow::Borrowed("snapshot"),
            }],
        };
        let base = vector_treatment_question(&vector(0.0, "t"), NORMAL);
        assert_eq!(base, vector_treatment_question(&vector(0.0, "t"), NORMAL));
        assert_ne!(base, vector_treatment_question(&vector(0.5, "t"), NORMAL));
        assert_ne!(base, vector_treatment_question(&vector(0.0, "u"), NORMAL));

        let input = |outcome: f64| CategoricalTreatmentInput {
            outcome: Cow::Owned(vec![outcome, 1.0]),
            row_snapshot: Cow::Borrowed("snapshot"),
            adjustment: vec![],
            levels: Cow::Owned(vec!["a".to_owned(), "b".to_owned()]),
        };
        let spec = |reference: &str| CategoricalTreatmentSpec {
            declared_levels: vec!["a".into(), "b".into()],
            scale: LevelScale::Unordered,
            reference: reference.into(),
            min_level_rows: 1,
            pairwise: vec![("a".into(), "b".into())],
            monotonicity: None,
            covariance: VectorCovariance::ModelBased,
        };
        let categorical = categorical_treatment_question(&input(0.0), &spec("a"), NORMAL);
        assert_eq!(categorical, categorical_treatment_question(&input(0.0), &spec("a"), NORMAL));
        assert_ne!(categorical, categorical_treatment_question(&input(0.5), &spec("a"), NORMAL));
        assert_ne!(categorical, categorical_treatment_question(&input(0.0), &spec("b"), NORMAL));
    }
}
