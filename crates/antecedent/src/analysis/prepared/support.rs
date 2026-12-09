//! Shared prepare-time predicates and score-table helpers.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::analysis::builder::DataInput;
use crate::analysis::execute::Study;
use crate::analysis::query_support::{prepared_rule, unsupported_combination};
use crate::error::CausalError;
use crate::inference::InferenceMode;
use crate::result::StudyResult;
use antecedent_core::{CausalQuery, Intervention, OutcomeFunctional};
use antecedent_data::TableView;
use antecedent_estimate::ScoreTable;

/// Sampling regularity shared by every unit of a prepare-time panel.
///
/// Refresh requires every unit to match the frozen regularity, so prepare
/// refuses a panel whose units already disagree rather than freezing one
/// unit's grid and then refusing the same data on refresh.
pub(super) fn multi_env_regularity(
    multi: &antecedent_data::MultiEnvironmentData,
) -> Result<antecedent_data::SamplingRegularity, CausalError> {
    let first =
        multi.environment(0).map_err(CausalError::rejected)?.time_index().regularity.clone();
    if multi.environments().iter().any(|env| env.time_index().regularity != first) {
        return Err(CausalError::Compile {
            message: "PreparedStudy requires every multi-env series to share one time-index \
                      regularity; align the environments before preparing"
                .into(),
        });
    }
    Ok(first)
}

pub(super) fn discrete_set_treatments(
    interventions: &[Intervention],
) -> Vec<antecedent_core::VariableId> {
    interventions
        .iter()
        .filter_map(|iv| match iv {
            Intervention::Set { variable, .. } => Some(*variable),
            _ => None,
        })
        .collect()
}

/// The declared independence units of a cluster-DML plan.
#[derive(Clone, Debug)]
pub(crate) struct ClusterUnits {
    pub(crate) spec: antecedent_estimate::ClusterDml,
    pub(crate) first: Vec<u32>,
    pub(crate) second: Option<Vec<u32>>,
}

pub(super) fn score_table_treatment_col(analysis: &Study, table: &ScoreTable) -> Option<Vec<f64>> {
    let DataInput::Tabular(data) = &analysis.data else {
        return None;
    };
    let values = data.float64_values(table.treatment).ok()?;
    let mut col = Vec::with_capacity(table.n_rows);
    for &idx in table.row_index.iter() {
        col.push(*values.get(usize::try_from(idx.get()).ok()?)?);
    }
    Some(col)
}

/// Whether the query's outcome functional is computed from the frozen score table
/// (exceedance, exceedance grid, quantile) rather than by the estimator itself.
pub(super) fn query_reads_score_table(query: &CausalQuery) -> bool {
    let functional = match query {
        CausalQuery::AverageEffect(q) => &q.outcome_functional,
        CausalQuery::Response(q) => &q.outcome_functional,
        CausalQuery::ConditionalEffect(q) => &q.inner.outcome_functional,
        _ => return false,
    };
    matches!(
        functional,
        OutcomeFunctional::Exceedance(_)
            | OutcomeFunctional::ExceedanceGrid(_)
            | OutcomeFunctional::Quantile(_)
    )
}

pub(super) fn overlay_prepared_score_functional(
    query: &CausalQuery,
    table: Option<&ScoreTable>,
    result: &mut StudyResult,
) -> Result<(), CausalError> {
    let Some(table) = table else {
        return Ok(());
    };
    if matches!(query, CausalQuery::AverageEffect(_))
        && result.logical_plan.estimator.as_deref() != Some("aipw")
    {
        return Ok(());
    }
    if !query_reads_score_table(query) {
        return Ok(());
    }
    let functional = match query {
        CausalQuery::AverageEffect(q) => &q.outcome_functional,
        CausalQuery::Response(q) => &q.outcome_functional,
        CausalQuery::ConditionalEffect(q) => &q.inner.outcome_functional,
        _ => return Ok(()),
    };
    // This private adapter is called only on the result just produced by the
    // current prepared execution. Never use it to restore a caller-mutated result.
    if matches!(&result.authority, crate::result::RuntimeRefutationAuthority::Invalidated) {
        return Err(CausalError::Conflict {
            what: "result",
            detail: "score functional overlay cannot issue authority for a modified result",
        });
    }
    let effect = result.estimate.as_effect().cloned().ok_or_else(|| CausalError::Compile {
        message: "score functional overlay requires an effect estimate".into(),
    })?;
    let (estimate, diagnostics) = if let Some(tau) = functional.quantile_level() {
        if let CausalQuery::Response(q) = query {
            crate::analysis::helpers::attach_joint_quantile_from_table(
                effect,
                table.clone(),
                q,
                tau,
            )?
        } else {
            crate::analysis::helpers::attach_quantile_from_table(effect, table.clone(), tau)?
        }
    } else {
        crate::analysis::helpers::attach_score_functional_grid(effect, table.clone())?
    };
    if functional.quantile_level().is_some()
        && let Some(response) = result.payload.response_mut()
    {
        response.estimate = antecedent_core::ResponseIdentification::PointIdentified(
            antecedent_core::ResponseValue::Scalar(estimate.ate),
        );
        let standard_error = estimate.se_analytic();
        // An interval needs a usable standard error; a missing or degenerate one
        // is withheld rather than published as a point-width band.
        response.uncertainty = if standard_error.is_finite() && standard_error > 0.0 {
            let half_width = crate::result::reported_se_interval_z() * standard_error;
            antecedent_core::ResponseUncertainty::Scalar {
                standard_error,
                lower: estimate.ate - half_width,
                upper: estimate.ate + half_width,
                level: 0.95,
                interpretation: antecedent_core::IntervalInterpretation::Confidence,
                draws: None,
            }
        } else {
            antecedent_core::ResponseUncertainty::None
        };
    }
    result.estimate = crate::PrimaryEstimate::Effect(estimate);
    result.rebind_interval(result.posterior.is_some());
    // Reports on the pre-overlay estimate cannot certify this new target.
    // The outer prepared boundary issues a fresh owner after the overlay.
    if !result.view.refutations.is_empty() {
        result.view.refutations.clear();
        result.view.diagnostics.push(antecedent_core::Diagnostic::new(
            "refute.score_functional.withheld",
            antecedent_core::DiagnosticKind::Scientific,
            antecedent_core::DiagnosticSeverity::Info,
            "refutations of the pre-overlay estimate are withheld for the score-derived target",
        ));
    }
    result.view.diagnostics.extend(diagnostics);
    result.authority = crate::result::RuntimeRefutationAuthority::Fresh;
    Ok(())
}

pub(super) fn ensure_prepared_supported(analysis: &Study) -> Result<(), CausalError> {
    if analysis.graph_posterior.is_some() {
        // Refuse here what every estimate click would refuse, before the
        // posterior identification cache is built.
        match (&analysis.data, &analysis.query) {
            (DataInput::Tabular(_), CausalQuery::Response(query)) => {
                // A derivative or multi-coordinate level is answered atom by atom, and each
                // atom's executor states its own refusals.
                if !crate::analysis::execute::atom_route_response(query) {
                    crate::analysis::execute::graph_posterior_response_supported(query)?;
                }
            }
            (DataInput::Temporal(_) | DataInput::Event(_), CausalQuery::Mediation(query))
                if matches!(analysis.settings.inference, InferenceMode::Frequentist)
                    && query.horizons.len() != 1 =>
            {
                return Err(crate::unsupported_reason!(
                    "route_not_supported",
                    detail = antecedent_core::reason_details::mediation_posterior::FREQUENTIST_MULTI_HORIZON,
                    "Frequentist DBN-posterior mediation is supported for one horizon; \
                     multi-horizon grids need their own joint uncertainty contract"
                ));
            }
            (DataInput::Temporal(_) | DataInput::Event(_), CausalQuery::Response(query)) => {
                crate::analysis::execute::dbn_posterior_response_supported(query)?;
            }
            _ => {}
        }
        // The recipe of the study's coordinate decides its graph-posterior cell.
        return if crate::analysis::lowering::GraphPosteriorCell::classify(analysis).is_some() {
            Ok(())
        } else {
            Err(crate::unsupported_reason!(
                "data_modality_not_supported",
                "graph_posterior on the prepared handle runs the graph-posterior route its \
                 coordinate's compile recipe names, on the table or series that route reads"
            ))
        };
    }
    // A study on the support matrix is admitted by its coordinate's recipe, read on its data.
    if let Some(route) = analysis.matrix_route() {
        route.map_err(crate::support::recipe_refusal_error)?;
        return if analysis.route_input_classified().is_some() {
            Ok(())
        } else {
            Err(unsupported_combination())
        };
    }
    let modality = crate::analysis::execute::data_modality(&analysis.data);
    let Some(rule) = prepared_rule(&analysis.query, modality) else {
        return Err(unsupported_combination());
    };
    if !rule.admits(analysis.graph.class(), analysis.structure_source) {
        return Err(rule.refusal());
    }
    if let DataInput::Panel(panel) = &analysis.data {
        crate::analysis::builder::refuse_unsupported_panel_route(
            &analysis.query,
            analysis.graph.class(),
            &analysis.settings.inference,
            panel,
            analysis.declared.split.as_ref(),
        )?;
    }
    Ok(())
}
