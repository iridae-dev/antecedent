//! Builder-independent execution for frequentist DAG attribution operations.
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    Arc, CausalError, CausalPosterior, CausalQuery, Dag, DataInput, Diagnostic, DiagnosticKind,
    DiagnosticSeverity, EffectEstimate, EstimatorId, ExecutionContext, GcmSlot,
    IdentificationResult, IdentifiedExecuteExtras, IdentifiedExecuteFinish,
    IdentifiedResultContext, IdentifierId, InferenceMode, Instant, OverlapPolicy,
    PhysicalExecutionPlan, Strategy, Study, StudyResult, TableView, TabularData, TimeSeriesData,
    VariableId, anomaly_attribution_query_with, bayesian_draw_count, elapsed_ns,
    finish_identified_execute_with_context, fit_gcm_internal, nan_effect,
    parametric_scm_identification,
};
use crate::analysis::prepared::Inspect;
use crate::analysis::proof_support::proof_supplies_method_and_functional;
use crate::analysis::structure_route::{
    AttributionFit, AttributionOutcome, attribution_quantities_weighted, change_quantities,
    difference_measure,
};
use crate::gcm::FitResampling;

mod model_uncertainty;
mod rows;
mod uncertainty;

/// Refits an intrinsic-influence attribution runs for its posterior over the mechanisms when
/// the study does not set the draw count: each refit is a full nested attribution.
const INTRINSIC_POSTERIOR_DRAWS: usize = 100;

/// The refit populations of one replicate: row weights when Bayesian, else counts.
fn population_refit<'a>(
    bayesian: bool,
    baseline: &'a [f64],
    comparison: &'a [f64],
) -> antecedent_attribution::PopulationRefit<'a> {
    if bayesian {
        antecedent_attribution::PopulationRefit::RowWeights { baseline, comparison }
    } else {
        antecedent_attribution::PopulationRefit::Counts { baseline, comparison }
    }
}

/// Whether `query` is an intrinsic-influence attribution.
pub(super) fn attribute_intrinsic_target(query: &CausalQuery) -> bool {
    matches!(
        query,
        CausalQuery::Attribute(attribute)
            if matches!(attribute.target, antecedent_core::AttributeTarget::IntrinsicInfluence(_))
    )
}

/// Whether `query` is an attribution or simulation the mechanism-refit resamplings cover: every
/// target of the fitted-model attribution and every simulation target, except mechanism-change
/// detection. A detection is a
/// two-sample test whose p-value is a tail probability of a null law of its statistic, not a
/// smooth functional of the refitted mechanisms, so it has neither a posterior over the
/// mechanisms nor a refit bootstrap; its Bayesian counterpart is the posterior probability of a
/// change under a declared prior.
fn attribute_refit_covered(query: &CausalQuery) -> bool {
    matches!(
        query,
        CausalQuery::Attribute(attribute)
            if !matches!(attribute.target, antecedent_core::AttributeTarget::MechanismChange { .. })
    ) || matches!(query, CausalQuery::Simulate(_))
}

/// Whether `query` is a mechanism-change detection, standalone or as an attribution target.
pub(crate) fn is_mechanism_change_query(query: &CausalQuery) -> bool {
    matches!(query, CausalQuery::MechanismChange(_))
        || matches!(
            query,
            CausalQuery::Attribute(attribute)
                if matches!(attribute.target, antecedent_core::AttributeTarget::MechanismChange { .. })
        )
}

/// Whether `query` is an attribution whose target is a unit change.
fn is_unit_change_attribute(query: &CausalQuery) -> bool {
    matches!(
        query,
        CausalQuery::Attribute(attribute)
            if matches!(attribute.target, antecedent_core::AttributeTarget::UnitChange(_))
    )
}

/// Whether `query` is a mechanism-change detection of an attribution that declares the prior
/// over the change indicator, so its Bayesian reading (the posterior probability of a change)
/// has what it needs.
pub(crate) fn mechanism_change_posterior_declared(query: &CausalQuery) -> bool {
    matches!(
        query,
        CausalQuery::Attribute(attribute)
            if matches!(
                &attribute.target,
                antecedent_core::AttributeTarget::MechanismChange { query, .. }
                    if query.change_prior.is_some()
            )
    )
}

/// Whether `query` is a temporal rollout of the fitted dynamics, the one simulation target that
/// runs on the lag-aligned unfolding of a `TemporalDag`.
fn rollout_query(query: &CausalQuery) -> bool {
    matches!(
        query,
        CausalQuery::Simulate(simulate)
            if matches!(simulate.target, antecedent_core::SimulationTarget::TemporalRollout { .. })
    )
}

/// Whether a fitted-model target runs on the lag-aligned unfolding of a `TemporalDag`: every
/// attribution target the refit resamplings cover, with block weights or block counts keeping
/// the serial dependence of consecutive times inside each block. A simulation, a mechanism
/// change and a unit change as queries of their own stay on a static DAG.
fn attribute_on_unfolding(query: &CausalQuery) -> bool {
    (attribute_refit_covered(query) && !matches!(query, CausalQuery::Simulate(_)))
        || rollout_query(query)
        || matches!(query, CausalQuery::UnitChange(_))
        || is_mechanism_change_query(query)
}

/// Whether the fitted-model target `query` has a posterior over the mechanisms: every
/// attribution target except mechanism-change detection (see [`attribute_refit_covered`]).
/// A simulation reports the fitted model's answer.
pub(crate) fn attribute_posterior_supported(query: &CausalQuery) -> bool {
    attribute_refit_covered(query)
}

/// Whether a replicate count gives `query` the mechanism-refit row bootstrap: every covered
/// target but intrinsic influence, which carries its own `fit_bootstrap`.
pub(crate) fn attribute_bootstrap_supported(query: &CausalQuery) -> bool {
    attribute_refit_covered(query) && !attribute_intrinsic_target(query)
}

/// Whether a draw of `query` is dear: it reruns a nested simulation, a Shapley game over
/// features or units, or a hybrid refit per coalition, rather than reading the refit
/// mechanisms once.
fn attribute_draw_is_dear(query: &CausalQuery) -> bool {
    use antecedent_core::{AttributeTarget, ChangeEstimator};
    let CausalQuery::Attribute(attribute) = query else {
        return matches!(query, CausalQuery::Simulate(_));
    };
    !matches!(
        &attribute.target,
        AttributeTarget::Paths { .. }
            | AttributeTarget::Anomaly(_)
            | AttributeTarget::DistributionChange {
                estimator: ChangeEstimator::Sampled { .. },
                ..
            }
            | AttributeTarget::RootCauses { estimator: ChangeEstimator::Sampled { .. }, .. }
    )
}

/// Posterior draws of a fitted-model attribution: the study's draw count, except that a target
/// whose every draw is a full nested attribution or Shapley game runs a bounded number of
/// refits unless the caller set the count.
pub(crate) fn attribute_posterior_draws(
    query: &CausalQuery,
    config: &crate::BayesianConfig,
) -> usize {
    if attribute_draw_is_dear(query) && !config.n_draws_explicit {
        config.n_draws.min(INTRINSIC_POSTERIOR_DRAWS)
    } else {
        config.n_draws
    }
}

/// Whether an attribution entry runs the sealed operation for the uncertainty it carries: the
/// posterior over the mechanisms under Bayesian inference, and the mechanism-refit row
/// bootstrap when replicates are requested.
pub(crate) fn attribute_runs_checked(
    query: &CausalQuery,
    inference: &InferenceMode,
    bootstrap_replicates: u32,
) -> bool {
    match inference {
        InferenceMode::Bayesian(_) => {
            attribute_posterior_supported(query) || mechanism_change_posterior_declared(query)
        }
        InferenceMode::Frequentist => {
            bootstrap_replicates > 0 && attribute_bootstrap_supported(query)
        }
    }
}

#[derive(Clone, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "private enum holding one attribution query per call; boxing the large variant would add an allocation for no benefit"
)]
enum AttributionTarget {
    Anomaly(antecedent_core::AnomalyAttributionQuery),
    Change(antecedent_core::ChangeAttributionQuery),
    /// A fitted-model route (attribution, simulation, mechanism change or unit
    /// change) that runs on the mechanisms its program fits.
    Model(CausalQuery),
}

enum SampledWeights {
    Legacy(Vec<f64>),
    Run(antecedent_attribution::temporal_resampling::RunWeights),
}
impl std::ops::Deref for SampledWeights {
    type Target = [f64];
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Legacy(values) => values,
            Self::Run(values) => values,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum AttributionProcedure {
    Point,
    SharedDirichletRowWeights {
        draws: usize,
    },
    /// Frequentist whole-procedure multinomial row bootstrap (static DAG only).
    RowBootstrap {
        replicates: u32,
    },
}

/// A frozen GCM attribution target and its prepare-time identification contract.
#[derive(Clone)]
pub(crate) struct CheckedAttributionOperation {
    graph: Dag,
    target: AttributionTarget,
    cache: Arc<crate::analysis::prepared::CachedStaticIdentification>,
    inference: InferenceMode,
    procedure: AttributionProcedure,
    estimator: EstimatorId,
    physical: std::sync::Arc<PhysicalExecutionPlan>,
    result_context: IdentifiedResultContext,
    /// Present when the source graph was a `TemporalDag`. The static `graph` is its unfolding.
    lag_aligned: Option<super::temporal_attribution::LagAlignedScm>,
    temporal_input: Option<super::temporal_attribution::CompleteWindowInput>,
    temporal_budget: Option<antecedent_core::TemporalBudget>,
    /// Mechanism fit of a fitted-model route.
    mechanisms: Arc<crate::analysis::structure_route::MechanismProgram>,
    /// Present when the source graph was a mixed graph whose attribution is identified: the
    /// noise blocks (districts of the ancestral sub-graph) that are the Shapley players. The
    /// static `graph` is then the directed part of the mixed graph.
    blocks: Option<Arc<[Vec<VariableId>]>>,
}

impl std::fmt::Debug for CheckedAttributionOperation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CheckedAttributionOperation")
            .field("target", &self.target)
            .field("estimand", &self.cache.estimand)
            .field("identification_status", &self.cache.identification.status)
            .field("identifier", &IdentifierId::GcmParametric)
            .field("inference", &self.inference)
            .field("procedure", &self.procedure)
            .field("estimator", &self.estimator)
            .finish_non_exhaustive()
    }
}

impl CheckedAttributionOperation {
    pub(crate) fn checked(
        study: &Study,
        physical: &std::sync::Arc<PhysicalExecutionPlan>,
        cache: &Arc<crate::analysis::prepared::CachedStaticIdentification>,
        ctx: &ExecutionContext,
    ) -> Result<Self, CausalError> {
        let mut budget =
            antecedent_core::TemporalBudget::new(ctx.temporal_materialization_limits());
        Self::checked_within(study, physical, cache, &mut budget, ctx)
    }

    pub(super) fn checked_within(
        study: &Study,
        physical: &std::sync::Arc<PhysicalExecutionPlan>,
        cache: &Arc<crate::analysis::prepared::CachedStaticIdentification>,
        budget: &mut antecedent_core::TemporalBudget,
        ctx: &ExecutionContext,
    ) -> Result<Self, CausalError> {
        Self::checked_on(study, physical, cache, attribution_graph(study, budget, ctx)?, None)
    }

    /// The operation on the directed part of an identified mixed graph, with its noise blocks
    /// as the Shapley players. `lag_aligned` is the unfolding when the mixed graph was temporal.
    pub(super) fn checked_blocks(
        study: &Study,
        physical: &std::sync::Arc<PhysicalExecutionPlan>,
        cache: &Arc<crate::analysis::prepared::CachedStaticIdentification>,
        resolved: (Dag, Option<super::temporal_attribution::LagAlignedScm>),
        blocks: Vec<Vec<VariableId>>,
    ) -> Result<Self, CausalError> {
        Self::checked_on(study, physical, cache, resolved, Some(Arc::from(blocks)))
    }

    fn checked_on(
        study: &Study,
        physical: &std::sync::Arc<PhysicalExecutionPlan>,
        cache: &Arc<crate::analysis::prepared::CachedStaticIdentification>,
        (graph, lag_aligned): (Dag, Option<super::temporal_attribution::LagAlignedScm>),
        blocks: Option<Arc<[Vec<VariableId>]>>,
    ) -> Result<Self, CausalError> {
        let target = match &study.query {
            CausalQuery::AnomalyAttribution(query) => {
                query.validate()?;
                AttributionTarget::Anomaly(query.clone())
            }
            CausalQuery::ChangeAttribution(query) => {
                query.validate()?;
                AttributionTarget::Change(query.clone())
            }
            query @ (CausalQuery::MechanismChange(_)
            | CausalQuery::UnitChange(_)
            | CausalQuery::Attribute(_)
            | CausalQuery::Simulate(_)) => {
                query.validate()?;
                AttributionTarget::Model(query.clone())
            }
            _ => {
                return Err(CausalError::Compile {
                    message: "checked attribution supports only anomaly, change and fitted-model \
                              targets"
                        .into(),
                });
            }
        };
        let fitted_model = matches!(target, AttributionTarget::Model(_));
        if blocks.is_some() && fitted_model {
            return Err(crate::compile_reason!(
                "route_not_supported",
                "{}: noise-block attribution supports only anomaly and change targets",
                antecedent_core::reason_details::attribute_refit::NOISE_BLOCKS_UNSUPPORTED
            ));
        }
        let target_query = target.query();
        if !study.declared.custom_validators.is_empty() {
            return Err(CausalError::Unsupported {
                message: "checked attribution does not support custom validators",
            });
        }
        if lag_aligned.is_some()
            && matches!(&study.query, CausalQuery::Simulate(_))
            && !rollout_query(&study.query)
        {
            return Err(crate::unsupported_reason!(
                "option_not_applicable",
                detail = antecedent_core::reason_details::simulate_refit::TEMPORAL_ROLLOUT_REQUIRED,
                "on a TemporalDag a simulation is a \
                 temporal rollout of the fitted dynamics: draws, policy values and \
                 counterfactuals of the unfolded graph would sample the lagged copies as \
                 exogenous columns. Next attempt: use a TemporalRollout \
                 target, or fit the one-slice model on a supplied Dag"
            ));
        }
        let (estimator, procedure) = attribution_procedure(&target, study)?;
        // An accepted graph is the structure's provenance, not a different graph: the
        // mechanisms are fitted on it exactly as on a supplied one.
        let structure_ok = matches!(
            study.structure_source,
            crate::support::StructureSource::Explicit | crate::support::StructureSource::Accepted
        );
        if !structure_ok
            || (fitted_model && lag_aligned.is_some() && !attribute_on_unfolding(&target_query))
            || cache.identification.query != target_query
            || physical.logical.query != target_query
            || !physical.binding().names(IdentifierId::GcmParametric, estimator)
        {
            return Err(CausalError::Compile {
                message: "attribution target, source graph, identification, or estimator does not match the checked operation".into(),
            });
        }
        let estimand = &cache.estimand;
        if !proof_supplies_method_and_functional(&cache.identification, estimand) {
            return Err(CausalError::Compile {
                message: "attribution estimand is absent from its identification result".into(),
            });
        }
        Ok(Self {
            graph: graph.clone(),
            target,
            cache: Arc::clone(cache),
            inference: study.settings.inference.clone(),
            procedure,
            estimator,
            physical: physical.clone(),
            result_context: IdentifiedResultContext::from_study(study),
            lag_aligned,
            temporal_input: None,
            temporal_budget: None,
            mechanisms: study.mechanisms.clone().unwrap_or_else(|| {
                Arc::new(crate::analysis::structure_route::MechanismProgram::standard())
            }),
            blocks,
        })
    }

    /// The anomaly scores of `query` on `model`: one Shapley player per ancestor noise term, or
    /// per noise block on a mixed graph.
    fn score_anomalies(
        &self,
        model: &crate::gcm::CompiledCausalModel,
        data: &TabularData,
        query: &antecedent_core::AnomalyAttributionQuery,
        ctx: &ExecutionContext,
    ) -> Result<Vec<antecedent_attribution::AnomalyScores>, CausalError> {
        match &self.blocks {
            None => anomaly_attribution_query_with(model, data, query, ctx),
            Some(blocks) => {
                antecedent_attribution::score_anomalies_blocks_with(model, data, query, blocks, ctx)
                    .map_err(CausalError::from)
            }
        }
    }

    /// The distribution-change attribution of `query` on `model`, with both populations refit
    /// under `refit` when it is given: one Shapley player per mechanism, or per noise block on
    /// a mixed graph.
    fn change_attribution(
        &self,
        model: &crate::gcm::CompiledCausalModel,
        data: &TabularData,
        query: &antecedent_core::ChangeAttributionQuery,
        options: &antecedent_attribution::DistributionChangeOptions,
        refit: Option<antecedent_attribution::PopulationRefit<'_>>,
        ctx: &ExecutionContext,
    ) -> Result<
        antecedent_attribution::ChangeAttributionResult,
        antecedent_attribution::AttributionError,
    > {
        use antecedent_attribution::PopulationRefit;
        if let Some(blocks) = &self.blocks {
            return antecedent_attribution::distribution_change_blocks(
                model,
                data,
                query,
                options,
                blocks,
                refit.as_ref(),
                ctx,
            );
        }
        match refit {
            None => antecedent_attribution::distribution_change(model, data, query, options, ctx),
            Some(PopulationRefit::RowWeights { baseline, comparison }) => {
                antecedent_attribution::distribution_change_with_row_weights(
                    model, data, query, options, baseline, comparison, ctx,
                )
            }
            Some(PopulationRefit::Counts { baseline, comparison }) => {
                antecedent_attribution::distribution_change_with_frequency_weights(
                    model, data, query, options, baseline, comparison, ctx,
                )
            }
        }
    }

    /// Fit the frozen unfolding on a fresh lag-aligned table.
    ///
    /// # Errors
    ///
    /// The operation was sealed on a static DAG, or fitting and scoring fail.
    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "the bounded operation keeps its execution inputs and resource accounting together"
    )]
    pub(crate) fn execute_series(
        &self,
        series: &TimeSeriesData,
        provenance: Option<&super::TemporalRowProvenance>,
        common_history: Option<u32>,
        shared_budget: Option<&mut antecedent_core::TemporalBudget>,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        let aligned = self.lag_aligned.as_ref().ok_or_else(|| CausalError::Compile {
            message: "temporal attribution lost its lag-aligned unfolding".into(),
        })?;
        if ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: "temporal attribution" });
        }
        let user_weighted = provenance.map_or_else(
            || series.storage().weights().is_some(),
            super::TemporalRowProvenance::user_sampling_weights,
        );
        // Mechanism selection and fitting are unweighted.
        super::series_weights::admit_series_weights(
            user_weighted,
            "temporal attribution",
            super::series_weights::SeriesWeightReading::unread(
                "its mechanism selection and fitting have no sampling-weighted construction",
            ),
        )?;
        let mut local_budget = provenance.map_or_else(
            || antecedent_core::TemporalBudget::new(ctx.temporal_materialization_limits()),
            |p| p.budget().clone(),
        );
        let budget = shared_budget.unwrap_or(&mut local_budget);
        let input = super::temporal_attribution::CompleteWindowInput::build(
            aligned,
            series,
            common_history.unwrap_or_else(|| aligned.history()),
            provenance,
            budget,
            ctx,
        )?;
        if self.result_context.query != self.query()
            || self.cache.identification.query != self.query()
            || !proof_supplies_method_and_functional(
                &self.cache.identification,
                &self.cache.estimand,
            )
        {
            return Err(CausalError::Compile {
                message: "attribution operation lost its checked target or identification binding"
                    .into(),
            });
        }
        let mut temporal_op = self.clone();
        temporal_op.temporal_input = Some(input.clone());
        temporal_op.temporal_budget = Some(budget.clone());
        let ticks = input.original_ticks();
        let source_bound = provenance.is_none().then_some(series.row_count());
        let mut result = match &self.target {
            AttributionTarget::Anomaly(query) => {
                let mut query = query.clone();
                let mut selector_lease = None;
                if let Some(requested) = &query.unit_rows {
                    if provenance.is_none() {
                        let count =
                            u64::try_from(requested.len()).map_err(|_| CausalError::Resource {
                                message: "anomaly row request size overflow".into(),
                            })?;
                        budget
                            .charge_work(count)
                            .map_err(|e| CausalError::Resource { message: e.to_string() })?;
                        let first_complete =
                            common_history.unwrap_or_else(|| aligned.history()) as usize;
                        for &row in requested.iter() {
                            if ctx.cancellation.is_cancelled() {
                                return Err(CausalError::Cancelled {
                                    stage: "temporal attribution",
                                });
                            }
                            if row < first_complete {
                                return Err(CausalError::Compile {
                                    message: format!(
                                        "anomaly requested original row {row} without complete observed history"
                                    ),
                                });
                            }
                        }
                    }
                    let selector = antecedent_core::PopulationSelector::Rows(requested.clone());
                    let (translated, lease) = Self::series_retained_selector(
                        &selector,
                        ticks,
                        source_bound,
                        budget,
                        ctx,
                    )?;
                    let antecedent_core::PopulationSelector::Rows(rows) = translated else {
                        unreachable!()
                    };
                    query.unit_rows = Some(rows);
                    selector_lease = lease;
                }
                let result = temporal_op.execute_anomaly(&query, input.table(), ctx, Some(ticks));
                drop(selector_lease);
                result
            }
            AttributionTarget::Change(query) => {
                let mut query = query.clone();
                let (baseline, _baseline_lease) = Self::series_retained_selector(
                    &query.baseline,
                    ticks,
                    source_bound,
                    budget,
                    ctx,
                )?;
                let (comparison, _comparison_lease) = Self::series_retained_selector(
                    &query.comparison,
                    ticks,
                    source_bound,
                    budget,
                    ctx,
                )?;
                query.baseline = baseline;
                query.comparison = comparison;
                temporal_op.execute_change(&query, input.table(), ctx)
            }
            AttributionTarget::Model(query) => {
                let needs_row_mapping = match query {
                    CausalQuery::MechanismChange(_) | CausalQuery::UnitChange(_) => true,
                    CausalQuery::Attribute(a) => matches!(
                        &a.target,
                        antecedent_core::AttributeTarget::DistributionChange { .. }
                            | antecedent_core::AttributeTarget::RootCauses { .. }
                            | antecedent_core::AttributeTarget::StructureChange { .. }
                            | antecedent_core::AttributeTarget::MechanismChange { .. }
                            | antecedent_core::AttributeTarget::Anomaly(_)
                            | antecedent_core::AttributeTarget::UnitChange(_)
                    ),
                    _ => false,
                };
                if needs_row_mapping {
                    let (query, _first_lease, _second_lease) = Self::series_model_query(
                        query,
                        ticks,
                        common_history.unwrap_or_else(|| aligned.history()),
                        source_bound,
                        budget,
                        ctx,
                    )?;
                    temporal_op.execute_model(&query, input.table(), Some(&input), ctx)
                } else {
                    temporal_op.execute_model(query, input.table(), Some(&input), ctx)
                }
            }
        }?;
        result.diagnostics.push(Diagnostic::new(
            "gcm.attribution.complete_observed_windows_v2",
            DiagnosticKind::Execution,
            DiagnosticSeverity::Info,
            format!("fit and score use {} eligible complete observed windows from {} source rows with common history {}; source row coordinates are preserved. V2 resampling splits disconnected runs and derives independent segment streams; circular bootstrap segments wrap only within their run.", input.ticks().len(), series.row_count(), common_history.unwrap_or_else(|| aligned.history())),
        ));
        Ok(result)
    }

    pub(crate) fn query(&self) -> CausalQuery {
        self.target.query()
    }

    pub(crate) fn graph(&self) -> &Dag {
        &self.graph
    }

    pub(crate) fn identification(&self) -> &IdentificationResult {
        &self.cache.identification
    }

    pub(crate) fn execute(
        &self,
        data: &TabularData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        if self.result_context.query != self.query()
            || self.cache.identification.query != self.query()
            || !proof_supplies_method_and_functional(
                &self.cache.identification,
                &self.cache.estimand,
            )
        {
            return Err(CausalError::Compile {
                message: "attribution operation lost its checked target or identification binding"
                    .into(),
            });
        }
        // Rows hidden by an analysis mask (a refit on a subset of the rows) are deleted before
        // fitting and scoring. A mask the route ignored would make every subset refit
        // reproduce the full-sample vector, and the subset refuter could never see a change.
        if matches!(self.target, AttributionTarget::Anomaly(_) | AttributionTarget::Change(_))
            && let Some((table, kept)) = Self::visible_rows(data)?
        {
            return match &self.target {
                AttributionTarget::Anomaly(query) => {
                    let query = antecedent_core::AnomalyAttributionQuery {
                        unit_rows: query
                            .unit_rows
                            .as_ref()
                            .map(|rows| Self::retained_positions(rows, &kept)),
                        ..query.clone()
                    };
                    self.execute_anomaly(&query, &table, ctx, Some(&kept))
                }
                AttributionTarget::Change(query) => {
                    let mut query = query.clone();
                    query.baseline = Self::retained_selector(&query.baseline, &kept);
                    query.comparison = Self::retained_selector(&query.comparison, &kept);
                    self.execute_change(&query, &table, ctx)
                }
                AttributionTarget::Model(_) => unreachable!("guarded above"),
            };
        }
        match &self.target {
            AttributionTarget::Anomaly(query) => self.execute_anomaly(query, data, ctx, None),
            AttributionTarget::Change(query) => self.execute_change(query, data, ctx),
            AttributionTarget::Model(query) => self.execute_model(query, data, None, ctx),
        }
    }

    /// Fit the program's mechanisms and run the fitted-model target on them, with the
    /// uncertainty its procedure carries: the posterior over the mechanisms under Bayesian
    /// inference, the mechanism-refit row (or block) bootstrap when replicates are requested,
    /// and the fitted model's point answer otherwise.
    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "the bounded operation keeps its execution inputs and resource accounting together"
    )]
    fn execute_model(
        &self,
        query: &CausalQuery,
        data: &TabularData,
        observed: Option<&super::temporal_attribution::CompleteWindowInput>,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        let started = Instant::now();
        let fit = self.model_fit(query, data.row_count());
        let change_query = match query {
            CausalQuery::MechanismChange(q) => Some(q),
            CausalQuery::Attribute(q) => match &q.target {
                antecedent_core::AttributeTarget::MechanismChange { query, .. } => Some(query),
                _ => None,
            },
            _ => None,
        };
        let (baseline_runs, comparison_runs) = if let Some(change) = change_query {
            let baseline = antecedent_attribution::resolve_rows(data, &change.baseline)
                .map_err(CausalError::rejected)?;
            let comparison = antecedent_attribution::resolve_rows(data, &change.comparison)
                .map_err(CausalError::rejected)?;
            (
                self.selected_temporal_runs(&baseline, ctx)?,
                self.selected_temporal_runs(&comparison, ctx)?,
            )
        } else {
            (None, None)
        };
        let reading = crate::analysis::structure_route::ChangeReading {
            block: self.lag_aligned.as_ref().map(|_| self.temporal_block_length(data.row_count())),
            bayesian: self.inference.is_bayesian() && is_mechanism_change_query(query),
            runs: baseline_runs
                .as_ref()
                .zip(comparison_runs.as_ref())
                .map(|(a, b)| (a.ranges(), b.ranges())),
            budget: self.temporal_budget.as_ref(),
        };
        let mut answer = super::structural_route::run_model_query_with_fit(
            &self.mechanisms,
            &self.graph,
            data,
            query,
            fit,
            super::structural_route::ModelRun {
                reading,
                unfolding: self.lag_aligned.as_ref(),
                observed,
                budget: self.temporal_budget.as_ref(),
            },
            ctx,
        )?;
        let mut posterior = None;
        match self.procedure {
            AttributionProcedure::SharedDirichletRowWeights { draws } => {
                let built = self.model_posterior(query, data, &answer, draws, observed, ctx)?;
                if let Some(index) = built.effect_column() {
                    answer.estimate.ate = built.summaries.mean[index];
                    answer.estimate.uncertainty.analytic.se = built.summaries.sd[index];
                }
                posterior = Some(built);
                answer.diagnostics.push(bayesian_attribution_diagnostic(&format!(
                    "Each draw refits every mechanism under {} (one weight vector per population \
                     for a change target), with the mechanism families held at the ones selected \
                     on the original rows, and recomputes the attribution on the refit: the \
                     posterior is over the mechanisms, given the empirical row law. The draws of \
                     every refit mean are referred to the Student-t posterior of a mean of the \
                     independently weighted rows or blocks (their spread about the posterior \
                     mean restored by (K + 1) / (K - 1) and mixed over a chi-square scale); an \
                     intrinsic influence keeps the refits its engine returned. The data \
                     references an attribution reads (feature means, parent means, anomaly \
                     reference) stay at their observed values.",
                    self.weights_description(data.row_count()),
                )));
            }
            AttributionProcedure::RowBootstrap { replicates } => {
                self.model_bootstrap(query, data, replicates, &mut answer, observed, ctx)?;
            }
            AttributionProcedure::Point => {
                if self.inference.is_bayesian()
                    && !attribute_posterior_supported(query)
                    && !is_mechanism_change_query(query)
                {
                    answer.diagnostics.push(Diagnostic::new(
                        "gcm.attribution.posterior_not_built",
                        DiagnosticKind::Scientific,
                        DiagnosticSeverity::Warning,
                        "this target reports the fitted model's answer under Bayesian \
                         inference: it is a test or a simulation, not a smooth functional of \
                         the refitted mechanisms. Next attempt: declare a prior over the change \
                         indicator for the posterior probability of a mechanism change, or use \
                         the counterfactual for a simulation.",
                    ));
                }
            }
        }
        if let Some(scope) = self.mechanism_refit_scope(query, data) {
            answer.diagnostics.push(scope.diagnostic());
        }
        let row_lease = if let Some(input) = observed {
            let lease = self.retain_mapped_rows(Self::model_row_count(&answer.slot)?, ctx)?;
            Self::remap_model_rows(&mut answer.slot, input.original_ticks(), ctx)?;
            lease
        } else {
            None
        };
        let (treatment, outcome) = super::gcm_query_vars(query)?;
        let mut result = finish_identified_execute_with_context(
            &self.result_context,
            Some(data),
            IdentifiedExecuteFinish::new(
                &self.physical,
                self.cache.identification.clone(),
                self.cache.estimand.clone(),
                answer.estimate,
                Strategy::new(IdentifierId::GcmParametric, self.estimator),
                treatment,
                outcome,
            )
            .identify_cached(true)
            .wall_time_ns(elapsed_ns(started))
            .extras(IdentifiedExecuteExtras {
                diagnostics: Some(answer.diagnostics),
                posterior,
                n_draws: self.published_draws(),
                gcm: Some(answer.slot),
                empty_provenance: true,
                ..Default::default()
            }),
        );
        if attribute_intrinsic_target(query) {
            result.decide_family_capability(
                ctx,
                crate::planner::lowered::ProgramCell::IntrinsicInfluenceAttribution,
                "antecedent.gcm.attribute_intrinsic_influence",
            )?;
        } else if self.inference.is_bayesian() && is_mechanism_change_query(query) {
            result.decide_family_capability(
                ctx,
                crate::planner::lowered::ProgramCell::MechanismChangeDetection,
                "antecedent.attribution.mechanism_change.posterior_probability",
            )?;
        } else if is_mechanism_change_query(query) {
            result.decide_family_capability(
                ctx,
                crate::planner::lowered::ProgramCell::MechanismChangeDetection,
                "antecedent.attribution.mechanism_change.detection",
            )?;
        } else if matches!(query, CausalQuery::UnitChange(_))
            || (!self.inference.is_bayesian()
                && self.procedure == AttributionProcedure::Point
                && is_unit_change_attribute(query))
        {
            // A unit change is the same point answer whether it is asked as a query of its own
            // or as an attribution target (which runs on the declared mechanism program).
            result.decide_family_capability(
                ctx,
                crate::planner::lowered::ProgramCell::UnitChangeAttribution,
                "antecedent.attribution.unit_change.contributions",
            )?;
        } else if self.lag_aligned.is_some()
            && self.procedure != AttributionProcedure::Point
            && matches!(query, CausalQuery::Attribute(_))
            && attribute_refit_covered(query)
        {
            // A lag-aligned refit attribution is an Attribute query on a temporal DAG: it is
            // decided by the Attribute-query capability whose evidence scores it, not by the
            // fitted-model operation route, which this executor does not run.
            result.decide_capability(
                ctx,
                crate::support::units_generated::STRUCTURAL_GCM_ATTRIBUTE_DAG.as_str(),
                "antecedent.gcm.attribute_mechanism_refit",
            )?;
        }
        if let Some(lease) = row_lease {
            result.retained_resources.push(lease);
        }
        Ok(result)
    }

    /// The weights one draw puts on the rows, in words.
    fn weights_description(&self, n: usize) -> String {
        match &self.lag_aligned {
            Some(_) => format!(
                "run-aware v2 Exp(1) weights for blocks of {} retained rows, split into independently weighted contiguous source-run segments",
                self.temporal_block_length(n)
            ),
            None => "one Dirichlet(1,…,1) row-weight vector".to_owned(),
        }
    }

    /// The mechanism-fit refits an intrinsic-influence target runs under this procedure.
    ///
    /// On a lag-aligned unfolding the refits resample or weight blocks of consecutive times, so
    /// the serial dependence of the series is kept inside each block.
    fn model_fit(&self, query: &CausalQuery, n: usize) -> Option<AttributionFit> {
        if !attribute_intrinsic_target(query) {
            return None;
        }
        let block = self.lag_aligned.as_ref().map(|_| self.temporal_block_length(n));
        match (self.procedure.clone(), block) {
            (AttributionProcedure::SharedDirichletRowWeights { draws }, block) => {
                Some(AttributionFit {
                    replicates: u32::try_from(draws).unwrap_or(u32::MAX),
                    resampling: block.map_or(FitResampling::DirichletRowWeights, |block| {
                        FitResampling::DirichletBlockWeights { block }
                    }),
                })
            }
            (_, Some(block)) => match query {
                CausalQuery::Attribute(attribute) => match &attribute.target {
                    antecedent_core::AttributeTarget::IntrinsicInfluence(target)
                        if target.fit_bootstrap_replicates > 0 =>
                    {
                        Some(AttributionFit {
                            replicates: target.fit_bootstrap_replicates,
                            resampling: FitResampling::BlockBootstrap { block },
                        })
                    }
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        }
    }

    /// Fits the GCM, scores every row against the query reference, and publishes the anomaly attribution.
    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "the bounded operation keeps its execution inputs and resource accounting together"
    )]
    fn execute_anomaly(
        &self,
        query: &antecedent_core::AnomalyAttributionQuery,
        data: &TabularData,
        ctx: &ExecutionContext,
        submitted_rows: Option<&[usize]>,
    ) -> Result<StudyResult, CausalError> {
        let started = Instant::now();
        let fitted = fit_gcm_internal(self.graph.clone(), data)?;
        // A series request names original ticks, translated by the entry path.
        // Keep the existing static scoring convention unchanged.
        let scorer_query = if self.lag_aligned.is_some() {
            query.clone()
        } else {
            antecedent_core::AnomalyAttributionQuery::new(query.targets.clone(), query.max_units)
                .with_reference(query.reference)
        };
        let scores = self.score_anomalies(&fitted.model, data, &scorer_query, ctx)?;
        let outcome = *query.targets.first().ok_or_else(|| CausalError::Compile {
            message: "checked anomaly target has no outcome variable".into(),
        })?;
        let posterior = self.anomaly_posterior(query, data, &fitted, &scores, outcome, ctx)?;
        let (estimate, bootstrap_diagnostic) =
            self.anomaly_bootstrap(query, data, &fitted, &scores, ctx)?;
        let (estimate, posterior, mut extra_diagnostics) =
            publish_lag_aligned(self.lag_aligned.is_some(), estimate, posterior);
        extra_diagnostics.extend(bootstrap_diagnostic);
        extra_diagnostics.extend(super::mechanism_fit_diagnostics(&fitted.assignments));
        // Scored rows are positions in the retained table; publish the submitted positions.
        let row_lease = if submitted_rows.is_some() && self.temporal_input.is_some() {
            let count = scores.iter().try_fold(0_usize, |n, score| {
                n.checked_add(score.rows.len()).ok_or_else(|| CausalError::Resource {
                    message: "temporal result row count overflow".into(),
                })
            })?;
            self.retain_mapped_rows(count, ctx)?
        } else {
            None
        };
        let scores = match submitted_rows {
            None => scores,
            Some(kept) => scores
                .into_iter()
                .map(|mut score| {
                    let rows = score
                        .rows
                        .iter()
                        .map(|&row| {
                            if ctx.cancellation.is_cancelled() {
                                return Err(CausalError::Cancelled {
                                    stage: "temporal attribution",
                                });
                            }
                            kept.get(row).copied().ok_or_else(|| CausalError::Compile {
                                message: "anomaly returned an invalid compact row".into(),
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    score.rows = rows.into();
                    Ok(score)
                })
                .collect::<Result<Vec<_>, CausalError>>()?,
        };
        if posterior.is_some() {
            let disclosure = if self.temporal_input.is_some() {
                match query.reference {
                    antecedent_core::AnomalyReference::Empirical => {
                        "Posterior uses v2 run-aware block weights on the observed complete windows, splitting disconnected source runs into independently derived segments. The empirical marginal reference is held fixed at the observed median and MAD; the interval is conditional on that realized reference."
                    }
                    antecedent_core::AnomalyReference::Fixed { .. } => {
                        "Posterior uses v2 run-aware block weights on the observed complete windows, splitting disconnected source runs into independently derived segments. The declared fixed marginal reference remains fixed across draws."
                    }
                }
            } else {
                match query.reference {
                    antecedent_core::AnomalyReference::Empirical => {
                        "Posterior is the Bayesian bootstrap of the mean anomaly score: each draw reweights the per-row scores by one shared Dirichlet(1,…,1) row-weight vector while holding the observed marginal reference (median / 1.4826·MAD) fixed, so the interval is for the mean relative to that realized sample's reference, not a fixed population functional."
                    }
                    antecedent_core::AnomalyReference::Fixed { .. } => {
                        "Posterior is the Bayesian bootstrap of the population mean anomaly score against the injected fixed reference: each draw reweights the per-row scores by one shared Dirichlet(1,…,1) row-weight vector, so the interval is a credible interval for the fixed functional μ_A = E_Y[−log 2Φ(−|Y − center|/scale)]."
                    }
                }
            };
            extra_diagnostics.push(bayesian_attribution_diagnostic(disclosure));
        }
        let mut result = finish_identified_execute_with_context(
            &self.result_context,
            Some(data),
            IdentifiedExecuteFinish::new(
                &self.physical,
                self.cache.identification.clone(),
                self.cache.estimand.clone(),
                estimate,
                Strategy::new(IdentifierId::GcmParametric, self.estimator),
                outcome,
                outcome,
            )
            .identify_cached(true)
            .extra_diagnostics(extra_diagnostics)
            .wall_time_ns(elapsed_ns(started))
            .extras(IdentifiedExecuteExtras {
                posterior,
                n_draws: self.published_draws(),
                gcm: Some(GcmSlot::Anomaly(scores)),
                empty_provenance: true,
                ..Default::default()
            }),
        );
        if let Some(lease) = row_lease {
            result.retained_resources.push(lease);
        }
        Ok(result)
    }

    /// Fits the GCM and publishes the distribution-change attribution with its optional posterior.
    fn execute_change(
        &self,
        query: &antecedent_core::ChangeAttributionQuery,
        data: &TabularData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        let started = Instant::now();
        let fitted = fit_gcm_internal(self.graph.clone(), data)?;
        let change = self
            .change_attribution(
                &fitted.model,
                data,
                query,
                &antecedent_attribution::DistributionChangeOptions::default(),
                None,
                ctx,
            )
            .map_err(CausalError::from)?;
        let mut estimate = EffectEstimate::new(
            change.total_change,
            f64::NAN,
            antecedent_core::AssumptionSet::default(),
            OverlapPolicy::ExplicitOverride,
        );
        let options = antecedent_attribution::DistributionChangeOptions::default();
        let posterior = self.change_posterior(query, data, &fitted.model, &options, ctx)?;
        let bootstrap_diagnostic = self
            .change_bootstrap(query, data, &fitted.model, &options, ctx)?
            .map(|(accounting, diagnostic)| {
                estimate.uncertainty.bootstrap = accounting;
                if self.lag_aligned.is_some() {
                    estimate.uncertainty.block.family =
                        Some(antecedent_estimate::CircularBlockFamily::RowBlock);
                }
                diagnostic
            });
        if let Some(posterior) = &posterior
            && let Some(index) = posterior.effect_column()
        {
            estimate.ate = posterior.summaries.mean[index];
            estimate.uncertainty.analytic.se = posterior.summaries.sd[index];
        }
        let (estimate, posterior, mut extra_diagnostics) =
            publish_lag_aligned(self.lag_aligned.is_some(), estimate, posterior);
        extra_diagnostics.extend(bootstrap_diagnostic);
        extra_diagnostics.extend(super::mechanism_fit_diagnostics(&fitted.assignments));
        if posterior.is_some() {
            extra_diagnostics.push(bayesian_attribution_diagnostic("Each population has one Dirichlet(1,…,1) row-weight vector per draw shared across mechanisms; total and Shapley components use the same weighted attribution."));
        }
        Ok(finish_identified_execute_with_context(
            &self.result_context,
            Some(data),
            IdentifiedExecuteFinish::new(
                &self.physical,
                self.cache.identification.clone(),
                self.cache.estimand.clone(),
                estimate,
                Strategy::new(IdentifierId::GcmParametric, self.estimator),
                query.outcome,
                query.outcome,
            )
            .identify_cached(true)
            .extra_diagnostics(extra_diagnostics)
            .wall_time_ns(elapsed_ns(started))
            .extras(IdentifiedExecuteExtras {
                posterior,
                n_draws: self.published_draws(),
                gcm: Some(GcmSlot::Change(change)),
                empty_provenance: true,
                ..Default::default()
            }),
        ))
    }
}

/// The per-source posterior columns of an intrinsic-influence attribution run under
/// Dirichlet row-weight refits: the contribution of each source in every refit.
fn intrinsic_posterior_columns(slot: &GcmSlot) -> Result<Vec<(String, Vec<f64>)>, CausalError> {
    let GcmSlot::Attribution(payload) = slot else {
        return Err(CausalError::Compile {
            message: "an intrinsic-influence posterior needs the attribution it was run on".into(),
        });
    };
    let AttributionOutcome::IntrinsicInfluence(result) = &payload.outcome else {
        return Err(CausalError::Compile {
            message: "an intrinsic-influence posterior needs an intrinsic-influence outcome".into(),
        });
    };
    if result.fit_draws.len() < 2 {
        return Err(crate::unsupported_reason!(
            "option_not_applicable",
            "the posterior over the mechanisms of an intrinsic-influence attribution needs its \
             mechanism refits, and too few completed (the planned simulation exceeds the draw \
             ceiling, or a refit failed). Next attempt: lower the outer, inner or replicate \
             draws, or request fewer draws, so every refit fits the budget"
        ));
    }
    Ok(result
        .sources
        .iter()
        .enumerate()
        .map(|(index, source)| {
            (
                format!("source[{}]", source.source.raw()),
                result.fit_draws.iter().map(|draw| draw[index]).collect(),
            )
        })
        .collect())
}

/// The replicates of a mechanism-refit resampling: the quantities' names, one row of values per
/// completed replicate, and the replicates that failed.
struct Replicates {
    names: Vec<String>,
    rows: Vec<Vec<f64>>,
    failed: u32,
}

impl Replicates {
    /// The values of each quantity across the completed replicates.
    fn columns(&self) -> Vec<(String, Vec<f64>)> {
        self.names
            .iter()
            .enumerate()
            .map(|(index, name)| (name.clone(), self.rows.iter().map(|row| row[index]).collect()))
            .collect()
    }
}

/// Publish accounting even if no replicate established a named quantity. This keeps a
/// requested all-failed bootstrap distinguishable from a point-only execution.
///
/// The estimate carries the standard error of the quantity its point is: `published` when the
/// route's point is a named quantity other than the first, else the first quantity.
fn disclose_model_bootstrap(
    outcome: &Replicates,
    requested: u32,
    published: Option<&str>,
    estimate: &mut EffectEstimate,
    disclosure: impl FnOnce(&str, &mut EffectEstimate) -> Diagnostic,
) -> Diagnostic {
    let columns = outcome.columns();
    let accounted: Vec<_> = columns
        .iter()
        .map(|(_, values)| super::gcm_bootstrap::accounting(values, outcome.failed, requested))
        .collect();
    let primary_index = published
        .and_then(|name| columns.iter().position(|(column, _)| column == name))
        .unwrap_or(0);
    let primary = accounted.get(primary_index).copied().unwrap_or_else(|| {
        let mut accounting = super::gcm_bootstrap::accounting(&[], outcome.failed, requested);
        // Empty successful rows are successful refits, but supply no scalar SE.
        accounting.replicates_ok = Some(u32::try_from(outcome.rows.len()).unwrap_or(u32::MAX));
        accounting
    });
    estimate.uncertainty.bootstrap = primary;
    let target = columns.get(primary_index).map_or("the attribution", |(name, _)| name.as_str());
    let mut diagnostic = disclosure(&format!("{target} of the fitted-model attribution"), estimate);
    if columns.is_empty() && !outcome.rows.is_empty() {
        diagnostic.severity = DiagnosticSeverity::Warning;
        diagnostic.message = format!(
            "fitted-model attribution bootstrap: {} refits completed without a named quantity, \
             {} refits failed; no standard error is published. Calibration is not_measured.",
            outcome.rows.len(),
            outcome.failed,
        )
        .into();
    }
    let fields: Vec<(String, String)> = columns
        .iter()
        .zip(&accounted)
        .map(|((name, _), accounting)| {
            (
                format!("bootstrap_se.{name}"),
                accounting.se.map_or_else(|| "unquantified".to_owned(), |se| format!("{se:.6e}")),
            )
        })
        .chain([
            ("replicates_ok".to_owned(), primary.replicates_ok.unwrap_or(0).to_string()),
            ("replicates_failed".to_owned(), primary.replicates_failed.unwrap_or(0).to_string()),
            ("calibration".to_owned(), "not_measured".to_owned()),
        ])
        .collect();
    diagnostic.with_fields(fields)
}

/// Lease `draws * columns` posterior values on the pool before the columns are filled.
fn admit_posterior_columns(
    ctx: &ExecutionContext,
    draws: usize,
    columns: usize,
) -> Result<antecedent_core::execution::AdmissionLease, CausalError> {
    let bytes = draws
        .checked_mul(columns)
        .and_then(|cells| cells.checked_mul(size_of::<f64>()))
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| CausalError::Resource {
            message: "attribution posterior size overflow".to_owned(),
        })?;
    ctx.acquire_admission(0, bytes).map_err(|error| {
        crate::error::resource_admission_error(error, super::super::stage::STAGE_ESTIMATE_POINT)
    })
}

/// A `TemporalDag` publishes the point, and for Bayesian the posterior mean, with no interval.
fn publish_lag_aligned(
    lag_aligned: bool,
    mut estimate: EffectEstimate,
    posterior: Option<CausalPosterior>,
) -> (EffectEstimate, Option<CausalPosterior>, Vec<Diagnostic>) {
    if !lag_aligned {
        return (estimate, posterior, Vec::new());
    }
    let mut diagnostics = vec![Diagnostic::new(
        "gcm.attribution.lag_aligned",
        DiagnosticKind::Execution,
        DiagnosticSeverity::Info,
        "attribution ran on the complete observed lag windows of the TemporalDag unfolding",
    )];
    if let Some(posterior) = &posterior {
        let mean = posterior.summaries.mean.first().copied().unwrap_or(f64::NAN);
        if mean.is_finite() {
            estimate.ate = mean;
            estimate.uncertainty.analytic.se =
                posterior.summaries.sd.first().copied().unwrap_or(f64::NAN);
        }
        diagnostics.push(Diagnostic::new(
            "gcm.attribution.block_bayesian_bootstrap",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Info,
            "v2 block weights split each drawn block at disconnected source runs and derive independent segment streams; every mechanism is refit under those weights; no coverage record measures this interval",
        ));
    }
    (estimate, posterior, diagnostics)
}

fn bayesian_attribution_diagnostic(detail: &str) -> Diagnostic {
    Diagnostic::new(
        "gcm.attribution.bayesian",
        DiagnosticKind::Scientific,
        DiagnosticSeverity::Info,
        format!(
            "Posterior is conditional on mechanism-family selection from the original unweighted data. {detail} It does not address model misspecification or causal identification."
        ),
    )
}

impl AttributionTarget {
    fn query(&self) -> CausalQuery {
        match self {
            Self::Anomaly(query) => CausalQuery::AnomalyAttribution(query.clone()),
            Self::Change(query) => CausalQuery::ChangeAttribution(query.clone()),
            Self::Model(query) => query.clone(),
        }
    }
}

/// Read-only target and procedure retained by a checked GCM attribution plan.
#[derive(Clone, Debug)]
pub struct CheckedAttributionInfo {
    /// Exact anomaly or distribution-change target.
    pub query: CausalQuery,
    /// Prepare-time identifier and estimator.
    pub identifier: crate::strategy_table::IdentifierId,
    /// Prepare-time estimator.
    pub estimator: crate::strategy_table::EstimatorId,
    /// Canonical supplied DAG edges.
    pub graph_edges: std::sync::Arc<[(u32, u32)]>,
    /// Identification status fixed at preparation.
    pub identification_status: antecedent_identify::IdentificationStatus,
}

impl Inspect for CheckedAttributionOperation {
    type Info = CheckedAttributionInfo;

    fn info(&self) -> CheckedAttributionInfo {
        let edges = self.graph().directed_edge_pairs_sorted();
        CheckedAttributionInfo {
            query: self.query(),
            identifier: IdentifierId::GcmParametric,
            estimator: self.estimator,
            graph_edges: edges.into(),
            identification_status: self.identification().status,
        }
    }
}

/// Resolves the static DAG, unfolding a `TemporalDag` over the supplied series when the source graph is temporal.
fn attribution_graph(
    study: &Study,
    budget: &mut antecedent_core::TemporalBudget,
    ctx: &ExecutionContext,
) -> Result<(Dag, Option<super::temporal_attribution::LagAlignedScm>), CausalError> {
    Ok(if let Some(dag) = study.graph.as_dag() {
        (dag.clone(), None)
    } else if let Some(temporal) = study.graph.as_temporal_dag() {
        let (DataInput::Temporal(series) | DataInput::Event(series)) = &study.data else {
            return Err(CausalError::Unsupported {
                message: "temporal attribution requires a time series",
            });
        };
        let aligned = super::temporal_attribution::LagAlignedScm::unfold_within(
            temporal, series, budget, ctx,
        )?;
        let dag = aligned.dag.clone();
        (dag, Some(aligned))
    } else {
        return Err(CausalError::Unsupported {
            message: "checked attribution requires a supplied DAG or TemporalDag",
        });
    })
}

/// Selects the estimator and inference procedure for the target, refusing prior-bearing Bayesian configurations.
fn attribution_procedure(
    target: &AttributionTarget,
    study: &Study,
) -> Result<(EstimatorId, AttributionProcedure), CausalError> {
    Ok(match (target, &study.settings.inference) {
        // The posterior over the mechanisms of a fitted-model target: Dirichlet row-weight
        // refits (block weights on a lag-aligned unfolding) of the mechanisms, the families
        // held at the ones selected on the data.
        (AttributionTarget::Model(query), InferenceMode::Bayesian(config))
            if attribute_posterior_supported(query) =>
        {
            if config.prior.is_some()
                || config.prior_artifact.is_some()
                || config.external_compose.is_some()
            {
                return Err(CausalError::Unsupported {
                    message: "Bayesian attribution uses its shared-row Bayesian bootstrap and does not accept coefficient priors or external prior composition",
                });
            }
            bayesian_draw_count(&study.settings.inference)?;
            let draws = attribute_posterior_draws(query, config);
            (EstimatorId::GcmFitBayesian, AttributionProcedure::SharedDirichletRowWeights { draws })
        }
        // The mechanism-refit bootstrap of a fitted-model target: multinomial rows of
        // independent subjects on a static DAG, circular blocks of consecutive times on a
        // lag-aligned TemporalDag unfolding.
        (AttributionTarget::Model(query), InferenceMode::Frequentist)
            if study.settings.bootstrap_replicates > 0 && attribute_bootstrap_supported(query) =>
        {
            if study.graph.as_dag().is_some() {
                super::gcm_bootstrap::require_subject_resampling(study.declared.sampling_design)?;
            } else {
                super::gcm_bootstrap::require_series_resampling(study.declared.sampling_design)?;
            }
            (
                EstimatorId::GcmFit,
                AttributionProcedure::RowBootstrap {
                    replicates: study.settings.bootstrap_replicates,
                },
            )
        }
        // Every other fitted-model target reports the fitted model's answer.
        (AttributionTarget::Model(_), _) => (EstimatorId::GcmFit, AttributionProcedure::Point),
        (_, InferenceMode::Frequentist) => {
            // A requested replicate count is the mechanism-refit bootstrap: multinomial
            // rows of independent subjects on a static DAG, circular blocks of consecutive
            // times on a lag-aligned TemporalDag unfolding.
            if study.settings.bootstrap_replicates > 0 && study.graph.as_dag().is_some() {
                super::gcm_bootstrap::require_subject_resampling(study.declared.sampling_design)?;
                (
                    EstimatorId::GcmFit,
                    AttributionProcedure::RowBootstrap {
                        replicates: study.settings.bootstrap_replicates,
                    },
                )
            } else if study.settings.bootstrap_replicates > 0
                && matches!(study.graph.class(), crate::accepted::GraphClass::TemporalDag)
            {
                super::gcm_bootstrap::require_series_resampling(study.declared.sampling_design)?;
                (
                    EstimatorId::GcmFit,
                    AttributionProcedure::RowBootstrap {
                        replicates: study.settings.bootstrap_replicates,
                    },
                )
            } else {
                (EstimatorId::GcmFit, AttributionProcedure::Point)
            }
        }
        (AttributionTarget::Anomaly(_), InferenceMode::Bayesian(config)) => {
            if config.prior.is_some()
                || config.prior_artifact.is_some()
                || config.external_compose.is_some()
            {
                return Err(CausalError::Unsupported {
                    message: "Bayesian attribution uses its shared-row Bayesian bootstrap and does not accept coefficient priors or external prior composition",
                });
            }
            (
                EstimatorId::GcmFitBayesian,
                AttributionProcedure::SharedDirichletRowWeights {
                    draws: bayesian_draw_count(&study.settings.inference)?,
                },
            )
        }
        (AttributionTarget::Change(_), InferenceMode::Bayesian(config)) => {
            if config.prior.is_some()
                || config.prior_artifact.is_some()
                || config.external_compose.is_some()
            {
                return Err(CausalError::Unsupported {
                    message: "Bayesian attribution uses its shared-row Bayesian bootstrap and does not accept coefficient priors or external prior composition",
                });
            }
            (
                EstimatorId::GcmAttributionBayesian,
                AttributionProcedure::SharedDirichletRowWeights {
                    draws: bayesian_draw_count(&study.settings.inference)?,
                },
            )
        }
    })
}

#[cfg(test)]
mod bayesian_checked_attribution_tests {
    use super::*;
    use crate::analysis::builder::RefuteSuite;
    use antecedent_core::{AnomalyAttributionQuery, CausalQuery, PopulationSelector, VariableId};
    use antecedent_data::TabularData;
    use antecedent_graph::DenseNodeId;

    #[test]
    fn fitted_model_bootstrap_discloses_all_failed_and_preserves_point() {
        let outcome = Replicates { names: vec![], rows: vec![], failed: 4 };
        let mut estimate = EffectEstimate::new(
            7.0,
            f64::NAN,
            antecedent_core::AssumptionSet::default(),
            OverlapPolicy::ExplicitOverride,
        );
        let diagnostic =
            disclose_model_bootstrap(&outcome, 4, None, &mut estimate, |target, estimate| {
                super::super::gcm_bootstrap::bootstrap_diagnostic(
                    target,
                    &estimate.uncertainty.bootstrap,
                )
            });
        let accounting = estimate.uncertainty.bootstrap;
        assert_eq!(estimate.ate.to_bits(), 7.0_f64.to_bits());
        assert_eq!(accounting.replicates_ok, Some(0));
        assert_eq!(accounting.replicates_failed, Some(4));
        assert!(accounting.se.is_none());
        assert_eq!(diagnostic.code.as_ref(), "gcm.frequentist_bootstrap");
        assert_eq!(diagnostic.severity, DiagnosticSeverity::Warning);
        assert!(diagnostic.message.contains("no standard error"));
        assert!(
            diagnostic
                .fields
                .iter()
                .any(|(k, v)| k.as_ref() == "replicates_failed" && v.as_ref() == "4")
        );
        assert!(!diagnostic.fields.iter().any(|(k, _)| k.starts_with("bootstrap_se.")));
        let point_only = EffectEstimate::new(
            7.0,
            f64::NAN,
            antecedent_core::AssumptionSet::default(),
            OverlapPolicy::ExplicitOverride,
        );
        assert_eq!(point_only.uncertainty.bootstrap.replicates_ok, None);
        assert_eq!(point_only.uncertainty.bootstrap.replicates_failed, None);
    }

    #[test]
    fn fitted_model_bootstrap_counts_empty_successes_and_named_controls() {
        let mut estimate = EffectEstimate::new(
            7.0,
            f64::NAN,
            antecedent_core::AssumptionSet::default(),
            OverlapPolicy::ExplicitOverride,
        );
        let empty = Replicates { names: vec![], rows: vec![vec![], vec![]], failed: 1 };
        let diagnostic =
            disclose_model_bootstrap(&empty, 3, None, &mut estimate, |target, estimate| {
                super::super::gcm_bootstrap::bootstrap_diagnostic(
                    target,
                    &estimate.uncertainty.bootstrap,
                )
            });
        assert_eq!(estimate.uncertainty.bootstrap.replicates_ok, Some(2));
        assert_eq!(estimate.uncertainty.bootstrap.replicates_failed, Some(1));
        assert!(estimate.uncertainty.bootstrap.se.is_none());
        assert_eq!(diagnostic.severity, DiagnosticSeverity::Warning);
        assert!(diagnostic.message.contains("without a named quantity"));
        assert!(!diagnostic.message.contains("too few replicates succeeded"));

        let success = Replicates {
            names: vec!["total_change".into()],
            rows: vec![vec![1.0], vec![2.0], vec![3.0]],
            failed: 0,
        };
        let diagnostic =
            disclose_model_bootstrap(&success, 3, None, &mut estimate, |target, estimate| {
                super::super::gcm_bootstrap::bootstrap_diagnostic(
                    target,
                    &estimate.uncertainty.bootstrap,
                )
            });
        assert_eq!(estimate.ate.to_bits(), 7.0_f64.to_bits());
        assert_eq!(estimate.uncertainty.bootstrap.se, Some(1.0));
        assert_eq!(estimate.uncertainty.bootstrap.replicates_ok, Some(3));
        assert_eq!(diagnostic.severity, DiagnosticSeverity::Info);
        assert!(diagnostic.fields.iter().any(|(k, _)| k.as_ref() == "bootstrap_se.total_change"));

        let partial =
            Replicates { names: vec!["total_change".into()], rows: vec![vec![1.0]], failed: 3 };
        let diagnostic =
            disclose_model_bootstrap(&partial, 4, None, &mut estimate, |target, estimate| {
                super::super::gcm_bootstrap::bootstrap_diagnostic(
                    target,
                    &estimate.uncertainty.bootstrap,
                )
            });
        assert_eq!(estimate.uncertainty.bootstrap.replicates_ok, Some(1));
        assert_eq!(estimate.uncertainty.bootstrap.replicates_failed, Some(3));
        assert!(estimate.uncertainty.bootstrap.se.is_none());
        assert_eq!(diagnostic.severity, DiagnosticSeverity::Warning);
    }

    #[test]
    fn fitted_model_bootstrap_publishes_the_standard_error_of_the_published_quantity() {
        let mut estimate = EffectEstimate::new(
            7.0,
            f64::NAN,
            antecedent_core::AssumptionSet::default(),
            OverlapPolicy::ExplicitOverride,
        );
        let outcome = Replicates {
            names: vec!["policy_mean".into(), "mean_difference".into()],
            rows: vec![vec![1.0, 10.0], vec![2.0, 30.0], vec![3.0, 50.0]],
            failed: 0,
        };
        let disclose = |published: Option<&str>, estimate: &mut EffectEstimate| {
            disclose_model_bootstrap(&outcome, 3, published, estimate, |target, estimate| {
                super::super::gcm_bootstrap::bootstrap_diagnostic(
                    target,
                    &estimate.uncertainty.bootstrap,
                )
            })
        };
        let diagnostic = disclose(Some("mean_difference"), &mut estimate);
        assert_eq!(estimate.uncertainty.bootstrap.se, Some(20.0));
        assert!(diagnostic.fields.iter().any(|(k, _)| k.as_ref() == "bootstrap_se.policy_mean"));
        assert!(
            diagnostic.fields.iter().any(|(k, _)| k.as_ref() == "bootstrap_se.mean_difference")
        );
        // An unnamed or absent quantity falls back to the first one.
        disclose(None, &mut estimate);
        assert_eq!(estimate.uncertainty.bootstrap.se, Some(1.0));
        disclose(Some("absent"), &mut estimate);
        assert_eq!(estimate.uncertainty.bootstrap.se, Some(1.0));
    }

    /// The reference leaves a simulated path as drawn and does nothing below three units.
    #[test]
    fn mechanism_refit_reference_leaves_paths_and_tiny_samples_as_drawn() {
        let mut rng = antecedent_core::CausalRng::from_seed(0x5EED_0A11);
        let first: Vec<f64> =
            (0..64).map(|_| antecedent_kernels::standard_normal(&mut rng)).collect();
        let mut columns = vec![
            ("total_change".to_owned(), first.clone()),
            ("step[0].path[0]".to_owned(), first.clone()),
        ];
        model_uncertainty::mechanism_refit_reference(&mut columns, 11, 1, &mut rng);
        assert_eq!(columns[1].1, first);
        let mut few = vec![("total_change".to_owned(), first.clone())];
        model_uncertainty::mechanism_refit_reference(&mut few, 2, 1, &mut rng);
        assert_eq!(few[0].1, first);
    }

    fn context() -> ExecutionContext {
        ExecutionContext::for_tests(0xBA71_5EED)
    }

    fn anomaly_fixture() -> (TabularData, Dag) {
        let x: Vec<f64> = (0..20).map(f64::from).collect();
        let y: Vec<f64> =
            (0..20).map(|i| if i == 19 { 200.0 } else { 2.0 * f64::from(i) }).collect();
        let data = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())])
            .expect("fixture data");
        let mut graph = Dag::with_variables(2);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        (data, graph)
    }

    fn change_fixture() -> (TabularData, Dag) {
        let x: Vec<f64> = (0..80).map(|i| f64::from(i % 40) * 0.1).collect();
        let y: Vec<f64> = (0..80)
            .map(|i| {
                let x = f64::from(i % 40) * 0.1;
                if i < 40 { 1.0 + 2.0 * x } else { 6.0 + 2.0 * x }
            })
            .collect();
        let data = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())])
            .expect("fixture data");
        let mut graph = Dag::with_variables(2);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        (data, graph)
    }

    fn checked_operation(
        data: &TabularData,
        graph: Dag,
        query: &CausalQuery,
        estimator: EstimatorId,
    ) -> CheckedAttributionOperation {
        let builder = crate::Study::tabular(data.clone())
            .graph(graph)
            .query(query.clone())
            .inference(InferenceMode::Bayesian(crate::BayesianConfig::conjugate().n_draws(24)));
        checked_operation_of(builder, query, estimator)
    }

    fn checked_operation_of(
        builder: crate::StudyBuilder,
        query: &CausalQuery,
        estimator: EstimatorId,
    ) -> CheckedAttributionOperation {
        let ctx = context();
        let builder = builder.refute(RefuteSuite::None);
        let study = builder.build().expect("study build");
        let physical = study.plan(&ctx).expect("physical plan");
        let outcome = match query {
            CausalQuery::AnomalyAttribution(query) => *query.targets.first().unwrap(),
            CausalQuery::ChangeAttribution(query) => query.outcome,
            _ => unreachable!(),
        };
        let (identification, estimand) =
            parametric_scm_identification(query.clone(), outcome, outcome);
        let cache = Arc::new(crate::analysis::prepared::CachedStaticIdentification {
            identification,
            estimand,
        });
        let operation = CheckedAttributionOperation::checked(
            &study,
            &Arc::new(physical.clone()),
            &cache,
            &ExecutionContext::for_tests(0),
        )
        .expect("Bayesian attribution plan");
        let info = operation.info();
        assert_eq!((info.identifier, info.estimator), (IdentifierId::GcmParametric, estimator));
        drop(study);
        operation
    }

    #[test]
    fn anomaly_posterior_executes_from_retained_operation_after_builder_drop() {
        let (data, graph) = anomaly_fixture();
        let query = CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new(
            [VariableId::from_raw(1)],
            100,
        ));
        let operation = checked_operation(&data, graph, &query, EstimatorId::GcmFitBayesian);
        let result = operation.execute(&data, &context()).expect("retained execution");
        let posterior = result.posterior.as_ref().expect("shared-row posterior");
        assert_eq!(posterior.draws.n_draws, 24);
        assert_eq!(posterior.draws.schema.n_quantities(), 1);
        assert!(posterior.summaries.mean[0].is_finite() && posterior.summaries.mean[0] > 0.0);
        let scores = result.anomaly().expect("anomaly scores");
        let target = scores.iter().find(|scores| scores.target == VariableId::from_raw(1)).unwrap();
        let top_row = target.scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(target.rows[top_row], 19, "known outlier remains the highest-scoring row");
        assert!(result.diagnostics.iter().any(|d| d.code.as_ref() == "gcm.attribution.bayesian"));
    }

    #[test]
    fn change_posterior_keeps_total_and_shapley_components_coupled() {
        let (data, graph) = change_fixture();
        let query = CausalQuery::ChangeAttribution(antecedent_core::ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        ));
        let operation =
            checked_operation(&data, graph, &query, EstimatorId::GcmAttributionBayesian);
        let result = operation.execute(&data, &context()).expect("retained execution");
        let posterior = result.posterior.as_ref().expect("shared-population posterior");
        let fresh = operation
            .execute(&data, &context().with_memory_limit(Some(1 << 30)))
            .expect("budgeted fresh refits");
        let fresh_draws = &fresh.posterior.as_ref().expect("budgeted posterior").draws;
        assert_eq!(posterior.draws.n_draws, fresh_draws.n_draws);
        assert_eq!(posterior.draws.schema.n_quantities(), fresh_draws.schema.n_quantities());
        for draw in 0..posterior.draws.n_draws {
            for quantity in 0..posterior.draws.schema.n_quantities() {
                assert_eq!(
                    posterior.draws.get(draw, quantity).unwrap().to_bits(),
                    fresh_draws.get(draw, quantity).unwrap().to_bits(),
                );
            }
        }
        assert_eq!(posterior.draws.n_draws, 24);
        assert!(posterior.summaries.mean[0].is_finite());
        let truth: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../assurance/verification/conformance/estimate/staged_attribution/expected.json"
        ))
        .unwrap();
        let expected = truth["change"]["total_change"].as_f64().unwrap();
        let tolerance = truth["change"]["tolerance"].as_f64().unwrap();
        assert!((posterior.summaries.mean[0] - expected).abs() < tolerance);
        for draw in 0..posterior.draws.n_draws {
            let total = posterior.draws.get(draw, 0).unwrap();
            let sum = (1..posterior.draws.schema.n_quantities())
                .map(|quantity| posterior.draws.get(draw, quantity).unwrap())
                .sum::<f64>();
            assert!((sum - total).abs() < 1e-8, "Shapley components must sum to total per draw");
        }
        assert!(result.diagnostics.iter().any(|d| d.code.as_ref() == "gcm.attribution.bayesian"));
    }

    /// A point-only refit publishes the same attribution and point as the full run and
    /// draws no bootstrap replicates.
    #[test]
    fn point_only_refit_keeps_the_attribution_and_skips_the_bootstrap() {
        let frequentist = |data: &TabularData, graph: Dag, query: &CausalQuery| {
            let builder = crate::Study::tabular(data.clone())
                .graph(graph)
                .query(query.clone())
                .inference(InferenceMode::Frequentist)
                .bootstrap_replicates(8);
            checked_operation_of(builder, query, EstimatorId::GcmFit)
        };
        let (data, graph) = anomaly_fixture();
        let query = CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new(
            [VariableId::from_raw(1)],
            100,
        ));
        let operation = frequentist(&data, graph, &query);
        let full = operation.execute(&data, &context()).expect("full execution");
        let point = operation.execute(&data, &context().with_point_only()).expect("point only");
        let (full_scores, point_scores) = (full.anomaly().unwrap(), point.anomaly().unwrap());
        assert_eq!(full_scores.len(), point_scores.len());
        for (full, point) in full_scores.iter().zip(point_scores) {
            assert_eq!(full.rows, point.rows);
            let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&full.scores), bits(&point.scores));
            assert_eq!(bits(&full.noise_contributions), bits(&point.noise_contributions));
        }
        let (full_effect, point_effect) =
            (full.estimate.as_effect().unwrap(), point.estimate.as_effect().unwrap());
        assert_eq!(full_effect.ate.to_bits(), point_effect.ate.to_bits());
        assert!(full_effect.uncertainty.bootstrap.replicates_ok.is_some());
        assert_eq!(point_effect.uncertainty.bootstrap.replicates_ok, None);

        let (data, graph) = change_fixture();
        let query = CausalQuery::ChangeAttribution(antecedent_core::ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        ));
        let operation = frequentist(&data, graph, &query);
        let full = operation.execute(&data, &context()).expect("full execution");
        let point = operation.execute(&data, &context().with_point_only()).expect("point only");
        let (full_change, point_change) =
            (full.change_attribution().unwrap(), point.change_attribution().unwrap());
        assert_eq!(full_change.total_change.to_bits(), point_change.total_change.to_bits());
        assert_eq!(full_change.contributions.len(), point_change.contributions.len());
        for (full, point) in full_change.contributions.iter().zip(point_change.contributions.iter())
        {
            assert_eq!(full.contribution.to_bits(), point.contribution.to_bits());
        }
        let (full_effect, point_effect) =
            (full.estimate.as_effect().unwrap(), point.estimate.as_effect().unwrap());
        assert_eq!(full_effect.ate.to_bits(), point_effect.ate.to_bits());
        assert!(full_effect.uncertainty.bootstrap.replicates_ok.is_some());
        assert_eq!(point_effect.uncertainty.bootstrap.replicates_ok, None);
    }

    /// A point-only run of a fitted-model bootstrap publishes the full run's point and
    /// attribution unchanged, with no replicate accounting and no bootstrap note.
    #[test]
    fn point_only_model_bootstrap_keeps_the_answer_and_skips_the_replicates() {
        let rows = 200_usize;
        let x: Vec<f64> =
            (0..rows).map(|i| (i % 17) as f64 * 0.2 + 0.1 * (i as f64).cos()).collect();
        let y: Vec<f64> =
            (0..rows).map(|i| 1.0 + 2.0 * x[i] + 0.4 * (i as f64 * 0.37).sin()).collect();
        let z: Vec<f64> =
            (0..rows).map(|i| 0.5 * x[i] + 1.5 * y[i] + 0.3 * (i as f64 * 0.91).cos()).collect();
        let data = antecedent_data::TabularData::from_f64_columns([
            ("x", x.as_slice()),
            ("y", y.as_slice()),
            ("z", z.as_slice()),
        ])
        .unwrap();
        let mut graph = antecedent_graph::Dag::with_variables(3);
        for (from, to) in [(0, 1), (0, 2), (1, 2)] {
            graph
                .insert_directed(
                    antecedent_graph::DenseNodeId::from_raw(from),
                    antecedent_graph::DenseNodeId::from_raw(to),
                )
                .unwrap();
        }
        let query = CausalQuery::Attribute(antecedent_core::AttributeQuery::new(
            antecedent_core::AttributeTarget::Paths {
                sources: std::sync::Arc::from([antecedent_core::VariableId::from_raw(0)]),
                outcome: antecedent_core::VariableId::from_raw(2),
                max_paths: 16,
                max_len: 4,
                through: std::sync::Arc::from([]),
            },
        ));
        let study = crate::Study::tabular(data)
            .graph(graph)
            .query(query)
            .inference(crate::InferenceMode::Frequentist)
            .refute(crate::RefuteSuite::None)
            .bootstrap_replicates(10)
            .build()
            .unwrap();
        let ctx = ExecutionContext::for_tests(31);
        let full = study.run(&ctx).unwrap();
        let point = study.run(&ctx.with_point_only()).unwrap();
        let (full_effect, point_effect) =
            (full.estimate.as_effect().unwrap(), point.estimate.as_effect().unwrap());
        assert_eq!(full_effect.ate.to_bits(), point_effect.ate.to_bits());
        assert_eq!(
            format!("{:?}", full.attribution().map(|payload| &payload.outcome)),
            format!("{:?}", point.attribution().map(|payload| &payload.outcome)),
        );
        assert!(full_effect.uncertainty.bootstrap.replicates_ok.is_some());
        assert_eq!(point_effect.uncertainty.bootstrap.replicates_ok, None);
        assert_eq!(point_effect.uncertainty.bootstrap.replicates_failed, None);
        assert_eq!(full.diagnostics.len(), point.diagnostics.len() + 1);
    }
}
