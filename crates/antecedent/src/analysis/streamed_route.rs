//! Which nuisance-model routes run as a streamed reduction when the resident design does not
//! fit the caller's memory limit.
//!
//! Two-stage least squares, inverse-probability weighting and cross-fitted AIPW reduce their
//! rows in closed form (see `antecedent_estimate::streamed_iv`, `streamed_propensity` and
//! `streamed_aipw`). A study streams when it
//! is a frequentist static average effect over a DAG, the estimator it resolves to has a
//! reduction and its configuration admits it, and nothing downstream needs the materialized
//! design: no refuter, no custom validator and, for weighting and AIPW, no bootstrap.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{OutcomeFunctional, TargetPopulation};
use antecedent_data::{ColumnView, TableView};

use crate::analysis::builder::RefuteSuite;
use crate::analysis::execute::{RouteInput, Study};
use crate::estimator_spec::EstimatorSpec;
use crate::planner::PhysicalExecutionPlan;
use crate::strategy_table::{EstimatorId, StaticEstimateInput, streams_static_effect};

/// The estimator `study` streams when its resident design does not fit, if it streams.
pub(crate) fn streamed_estimator(
    study: &Study,
    plan: &PhysicalExecutionPlan,
    estimand: &antecedent_expr::IdentifiedEstimand,
) -> Option<(EstimatorId, u64, u64)> {
    if !study.settings.inference.is_frequentist()
        || study.graph_posterior.is_some()
        || study.declared.tiered.is_some()
        || !study.declared.custom_validators.is_empty()
        || !matches!(study.settings.refute, RefuteSuite::None)
    {
        return None;
    }
    let RouteInput::StaticAteDag { data, query, .. } = study.route_input_classified()? else {
        return None;
    };
    if !matches!(query.outcome_functional, OutcomeFunctional::Mean)
        || !matches!(query.target_population, TargetPopulation::AllObserved)
    {
        return None;
    }
    let estimator = plan.logical.record.estimator.as_deref()?.parse::<EstimatorId>().ok()?;
    if !PhysicalExecutionPlan::runs_streamed_reduction(estimator)
        || matches!(estimator, EstimatorId::LinearAdjustmentAte)
    {
        // The linear adjustment sizes and streams itself when it retains an operation.
        return None;
    }
    let spec = study
        .declared
        .estimator_spec
        .as_deref()
        .cloned()
        .unwrap_or(EstimatorSpec::Default(estimator));
    let input = StaticEstimateInput {
        data,
        estimand,
        query,
        bootstrap_replicates: study.settings.bootstrap_replicates,
        overlap_policy: study.declared.overlap_policy,
        population_registry: study.declared.population_registry.as_ref(),
        sampling_design: study.declared.sampling_design,
    };
    if !streams_static_effect(&spec, estimator, &input) {
        return None;
    }
    // Eligibility depends on the projected columns, including excluded instruments.
    let reads_float64 = [query.treatment, query.outcome]
        .into_iter()
        .chain(estimand.adjustment_set.iter().copied())
        .chain(estimand.instruments.iter().copied())
        .all(|id| matches!(data.column(id), Ok(ColumnView::Float64(_))));
    let iterations = u64::from(match &spec {
        EstimatorSpec::PropensityWeighting(config) => config.glm_options.max_iter,
        EstimatorSpec::Aipw(config) => config.glm_options.max_iter,
        _ => antecedent_stats::GlmOptions::default().max_iter,
    });
    let passes = match estimator {
        EstimatorId::PropensityWeighting => 2 * iterations + 4,
        EstimatorId::Aipw => {
            antecedent_estimate::DEFAULT_AIPW_FOLDS as u64 * (2 * iterations + 6) + 2
        }
        _ => 2,
    };
    // Both propensity models and the per-arm AIPW outcome models use the
    // intercept and adjustment columns. IV also reads the excluded instruments
    // and a treatment column into its joint cross-products.
    let columns = 1 + estimand.adjustment_set.len() as u64;
    let columns = if estimator == EstimatorId::Iv2Sls {
        columns.checked_add(1 + estimand.instruments.len() as u64)?
    } else {
        columns
    };
    reads_float64.then_some((estimator, passes, columns))
}
