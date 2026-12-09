//! Shared assembly of the Bayesian design-based routes: panel difference-in-differences,
//! synthetic control and the fuzzy-jump / kink local ratio.
//!
//! These routes are reported with calibration status `not_measured`. A posterior here is the declared
//! outcome model's belief about the same estimand the frequentist row estimates. It never
//! supplies or tests an identifying premise: the design's premises stay declared in the
//! result's assumptions, and no calibration or coverage evidence covers the credible interval.
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    Arc, BayesianConfig, CausalError, CausalPosterior, Diagnostic, DiagnosticKind,
    DiagnosticSeverity, EffectEstimate, IdentificationResult, IdentifiedEstimand,
    IdentifiedExecuteExtras, IdentifiedExecuteFinish, IdentifiedResultContext,
    InferenceDiagnostics, Instant, OverlapPolicy, PhysicalExecutionPlan, Strategy, StudyResult,
    TabularData, VariableId, elapsed_ns, finish_identified_execute_with_context,
};
use antecedent_prob::{PosteriorDraws, PosteriorQuantityKind, PosteriorSchema};

/// Sampler record of a Metropolis-within-Gibbs fit, kept on the posterior's diagnostics.
pub(super) struct SamplerRecord {
    pub(super) chains: u32,
    pub(super) max_split_rhat: f64,
    pub(super) min_bulk_ess: f64,
    pub(super) acceptance_rate: f64,
}

/// What one Bayesian design fit reports before it is assembled into a result.
pub(super) struct DesignPosterior {
    /// Posterior columns; the first `Effect` column is the primary quantity.
    pub(super) columns: Vec<(PosteriorQuantityKind, Vec<f64>)>,
    /// Reported scalar.
    pub(super) point: f64,
    /// Posterior standard deviation of the scalar, `NaN` when none is reported.
    pub(super) point_sd: f64,
    /// Rows or subjects behind the posterior.
    pub(super) n_obs: u64,
    /// The interval is withheld: the posterior carries draws but no credible interval is published.
    pub(super) interval_withheld: bool,
    /// Backend identifier of the posterior.
    pub(super) backend: &'static str,
    /// Model scope sentence.
    pub(super) model: String,
    /// Model-level assumptions: identifier and description, recorded as declared.
    pub(super) assumptions: Vec<(&'static str, String)>,
    /// Route-specific diagnostics.
    pub(super) diagnostics: Vec<Diagnostic>,
    /// Notes kept on the posterior's inference diagnostics.
    pub(super) notes: Vec<String>,
    /// Sampler summary of a simulated posterior.
    pub(super) sampler: Option<SamplerRecord>,
}

/// The retained facts a Bayesian design fit is finished with.
#[derive(Clone, Copy)]
pub(super) struct DesignFinish<'a> {
    pub(super) context: &'a IdentifiedResultContext,
    pub(super) data: &'a TabularData,
    pub(super) physical: &'a PhysicalExecutionPlan,
    pub(super) identification: &'a IdentificationResult,
    pub(super) estimand: &'a IdentifiedEstimand,
    pub(super) outcome: VariableId,
    pub(super) config: &'a BayesianConfig,
    pub(super) started: Instant,
}

/// Refuse a configuration these routes' built-in Gaussian models cannot honor.
pub(super) fn require_built_in_model(
    config: &BayesianConfig,
    route: &str,
) -> Result<(), CausalError> {
    if config.backend == antecedent_estimate::BayesianBackendKind::ConjugateGaussian
        && !config.has_transfer()
    {
        return Ok(());
    }
    Err(crate::compile_reason!(
        "option_not_applicable",
        "{route} fits its own built-in Gaussian model, so a backend choice, a transferred prior \
         or a custom prior set does not apply. Next attempt: Bayesian inference with the \
         conjugate backend, prior_scale and n_draws only, and no prior artifact"
    ))
}

/// Typed refusal of a design option the Bayesian counterpart does not read, naming the
/// next attempt.
pub(super) fn unread_option(route: &str, option: &str, next: &str) -> CausalError {
    crate::compile_reason!(
        "route_not_supported",
        "{route} does not read {option}. Next attempt: {next}"
    )
}

/// [`unread_option`] that leads with the registered `detail` id of the refusal.
pub(super) fn unread_option_detail(
    detail: &str,
    route: &str,
    option: &str,
    next: &str,
) -> CausalError {
    crate::compile_reason!(
        "route_not_supported",
        "{detail}: {route} does not read {option}. Next attempt: {next}"
    )
}

/// Assemble a posterior from equal-length named columns.
pub(super) fn assemble_posterior(
    columns: &[(PosteriorQuantityKind, Vec<f64>)],
    identification: &IdentificationResult,
    assumptions: antecedent_core::AssumptionSet,
    diagnostics: InferenceDiagnostics,
) -> Result<CausalPosterior, CausalError> {
    let n_draws = columns.first().map_or(0, |(_, draws)| draws.len());
    if n_draws < 2 || columns.iter().any(|(_, draws)| draws.len() != n_draws) {
        return Err(CausalError::Compile {
            message: "a Bayesian design route produced posterior columns of unequal length".into(),
        });
    }
    let mut values = Vec::with_capacity(n_draws * columns.len());
    for (_, draws) in columns {
        values.extend_from_slice(draws);
    }
    let schema = PosteriorSchema {
        quantities: columns.iter().map(|(kind, _)| kind.clone()).collect::<Vec<_>>().into(),
    };
    let samples = PosteriorDraws::from_column_major(schema, n_draws, Arc::<[f64]>::from(values))
        .map_err(CausalError::from)?;
    let summaries = samples.summarize();
    Ok(CausalPosterior {
        draws: samples,
        summaries,
        identification: identification.status,
        prior_sensitivity: None,
        conflict_summary: None,
        diagnostics,
        assumptions,
        unidentified_mass: 0.0,
        subsampled_out_mass: 0.0,
        unevaluable_mass: 0.0,
        early_stopped: false,
        treatment_contrast: None,
        preparation: None,
    })
}

/// Declared model assumption of an estimation stage; the design's identifying premises are
/// carried unchanged beside it.
pub(super) fn model_assumption(
    backend: &str,
    id: &str,
    description: &str,
) -> antecedent_core::AssumptionRecord {
    antecedent_core::AssumptionRecord {
        assumption: antecedent_core::Assumption::Custom {
            id: Arc::from(id),
            description: Arc::from(description),
        },
        source: antecedent_core::AssumptionSource::AlgorithmDefault {
            algorithm: Arc::from(backend),
        },
        scope: antecedent_core::AssumptionScope::Estimation,
        status: antecedent_core::AssumptionStatus::Declared,
    }
}

/// Finish a Bayesian design fit into the study's result: an unsupported posterior whose
/// declared identifying premises stay declared. The caller names the identifier and estimator
/// its route ran; there is no default, so a route cannot inherit another design's label.
pub(super) fn finish_design_posterior_as(
    args: DesignFinish<'_>,
    fit: DesignPosterior,
    strategy: Strategy,
) -> Result<StudyResult, CausalError> {
    let DesignFinish {
        context,
        data,
        physical,
        identification,
        estimand,
        outcome,
        config,
        started,
    } = args;
    let mut posterior_assumptions = identification.required_assumptions.clone();
    for (id, description) in &fit.assumptions {
        posterior_assumptions.push(model_assumption(fit.backend, id, description));
    }
    let mut inference = InferenceDiagnostics::analytic(fit.backend);
    inference.notes = fit.notes.iter().map(|note| Arc::<str>::from(note.as_str())).collect();
    if let Some(sampler) = &fit.sampler {
        inference.n_chains = Some(sampler.chains);
        inference.rhat_max = Some(sampler.max_split_rhat);
        inference.ess_bulk_min = Some(sampler.min_bulk_ess);
        inference.mean_accept_prob = Some(sampler.acceptance_rate);
    }
    let posterior =
        assemble_posterior(&fit.columns, identification, posterior_assumptions, inference)?;
    let n_draws = posterior.draws.n_draws;
    let estimate = EffectEstimate::new(
        fit.point,
        fit.point_sd,
        identification.required_assumptions.clone(),
        OverlapPolicy::ExplicitOverride,
    )
    .with_n_obs(fit.n_obs);
    let mut diagnostics = vec![
        Diagnostic::new(
            "estimate.quasi.bayesian.unsupported",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Info,
            "Bayesian route with calibration status `not_measured`: no coverage record \
             covers this posterior, and the prior supplies no identifying premise",
        ),
        Diagnostic::new(
            "estimate.quasi.bayesian.model_scope",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Info,
            format!("{}; prior_scale={}; n_draws={n_draws}", fit.model, config.prior_scale),
        ),
    ];
    diagnostics.extend(fit.diagnostics);
    let finish = IdentifiedExecuteFinish::new(
        physical,
        identification.clone(),
        estimand.clone(),
        estimate,
        strategy,
        outcome,
        outcome,
    )
    .extra_diagnostics(diagnostics)
    .wall_time_ns(elapsed_ns(started))
    .extras(IdentifiedExecuteExtras {
        posterior: Some(posterior),
        n_draws: Some(u32::try_from(n_draws).unwrap_or(u32::MAX)),
        ..Default::default()
    });
    let mut result = finish_identified_execute_with_context(context, Some(data), finish);
    result.treatment = None;
    result.support_status = None;
    if fit.interval_withheld {
        result.extras.interval = None;
    }
    Ok(result)
}

/// Posterior draws every design-posterior support row was measured with.
pub(super) const DESIGN_ROW_MEASURED_DRAWS: usize = 2_000;

/// State the graphless route a Bayesian design posterior ran under. When the selected `route`
/// admits `observed` and the posterior holds at least the measured number of draws, the "no
/// coverage record" diagnostic is replaced by one naming the route, with the route id and the
/// observed support in its fields so the artifact check recomputes the admission. A fit the
/// route does not admit is left as it was.
pub(super) fn state_design_posterior_row(
    result: &mut StudyResult,
    route: crate::support::GraphlessRoute,
    observed: crate::support::GraphlessAssignmentSupport,
) {
    state_row_with_resamples(
        result,
        route,
        observed,
        antecedent_io::graphless_support::GraphlessResampleSupport::default(),
    );
}

/// [`state_design_posterior_row`] for a route that carries a resampling threshold: `resampled`
/// is the observed first-stage strength and the draws behind the interval.
pub(super) fn state_row_with_resamples(
    result: &mut StudyResult,
    route: crate::support::GraphlessRoute,
    observed: crate::support::GraphlessAssignmentSupport,
    resampled: antecedent_io::graphless_support::GraphlessResampleSupport,
) {
    let draws = result.posterior.as_ref().map_or(0, |posterior| posterior.draws.n_draws);
    if draws < DESIGN_ROW_MEASURED_DRAWS
        || !crate::support::admits_resampled(route, observed, resampled)
    {
        result.note_graphless_scope_declined();
        return;
    }
    let key = route.key();
    result.set_unit(Some(crate::support::graphless_unit(route)));
    result
        .diagnostics
        .retain(|diagnostic| diagnostic.code.as_ref() != "estimate.quasi.bayesian.unsupported");
    let mut fields =
        antecedent_io::graphless_support::design_posterior_row_statement(key, observed, resampled);
    fields.push((antecedent_io::graphless_support::ROUTE_FIELD.to_owned(), route.id()));
    result.diagnostics.push(
        Diagnostic::new(
            antecedent_io::graphless_support::DESIGN_POSTERIOR_ROW_CODE,
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Info,
            format!(
                "supported graphless row {}/{}/{}/{}: the design, the method and the observed \
                 support match the row; the identifying premises stay declared, and the prior \
                 supplies none",
                key.family, key.design, key.method, key.inference_claim
            ),
        )
        .with_fields(fields),
    );
}

/// A named effect quantity.
pub(super) fn effect_quantity(name: impl AsRef<str>) -> PosteriorQuantityKind {
    PosteriorQuantityKind::Effect { name: Arc::from(name.as_ref()) }
}

/// A named descriptive scalar quantity.
pub(super) fn scalar_quantity(name: impl AsRef<str>) -> PosteriorQuantityKind {
    PosteriorQuantityKind::Scalar { name: Arc::from(name.as_ref()) }
}
