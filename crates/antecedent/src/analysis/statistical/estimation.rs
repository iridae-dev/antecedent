//! Retained-provider statistical estimation.

use crate::analysis::supplied_terminal::{enter_family, nested_family};
use crate::planner::lowered::ProgramCell;
use antecedent_estimate::EmpiricalTableEstimator;

use super::{
    Assignment, ExecutionContext, IoError, PreparedStudy, StatisticalPreparedState,
    StatisticalStudyResult, VariableId, apply_posterior_draw_floor, assignments, bayesian_provider,
    err, estimate_err, point_options,
};

/// The identity of one statistical publication: the entry and the provider with every learned
/// hyperparameter.
fn estimation_question(entry: &str, estimator: EmpiricalTableEstimator) -> [u8; 32] {
    use crate::analysis::supplied_identity::Declaration;
    let mut d = Declaration::new("antecedent.statistical.estimation.v2");
    d.field("entry", entry).field("estimator", &estimator.identity());
    d.finish()
}

#[derive(Default)]
#[allow(clippy::struct_excessive_bools, reason = "Independent output kinds can each be published.")]
pub(super) struct StatisticalEvidence {
    #[cfg(feature = "evidence-trace")]
    point: bool,
    #[cfg(feature = "evidence-trace")]
    point_interval: bool,
    #[cfg(feature = "evidence-trace")]
    posterior: bool,
    #[cfg(feature = "evidence-trace")]
    posterior_interval: bool,
}

impl StatisticalEvidence {
    #[cfg_attr(
        not(feature = "evidence-trace"),
        allow(
            clippy::needless_pass_by_value,
            reason = "Trace builds consume this iterator over completed estimates."
        )
    )]
    pub(super) fn from_results<'a>(
        results: impl IntoIterator<Item = &'a StatisticalStudyResult>,
    ) -> Self {
        #[cfg(not(feature = "evidence-trace"))]
        let _ = results;
        #[cfg(feature = "evidence-trace")]
        {
            let mut evidence = Self::default();
            for result in results {
                evidence.point = true;
                evidence.point_interval |= result.estimate().atom_intervals.is_some()
                    || result.estimate().mean_intervals.is_some();
                if let Some(posterior) = result.bayesian_estimate() {
                    evidence.posterior |= !posterior.distributions.is_empty();
                    evidence.posterior_interval |= !posterior.atom_intervals.is_empty()
                        || !posterior.mean_intervals.is_empty();
                }
            }
            evidence
        }
        #[cfg(not(feature = "evidence-trace"))]
        Self {}
    }
}

impl PreparedStudy<StatisticalPreparedState> {
    pub(super) fn bayesian_estimates(
        &self,
        ctx: &ExecutionContext,
        requests: &[Assignment],
    ) -> Result<Option<Vec<antecedent_estimate::BayesianStatisticalTransportEstimate>>, IoError>
    {
        let Some(provider) = bayesian_provider(self.state.options.estimator) else {
            return Ok(None);
        };
        let mut estimates = antecedent_estimate::evaluate_bayesian_statistical_transport_grid(
            &self.state.functional,
            &self.state.input,
            requests,
            self.state.limits,
            antecedent_estimate::statistical_transport::BayesianStatisticalTransportOptions {
                provider,
                draws: self.state.options.posterior_draws,
                coverage_level: self.state.options.coverage_level,
                max_joint_cells: self.state.options.max_joint_cells,
            },
            ctx,
        )
        .map_err(estimate_err)?;
        for estimate in &mut estimates {
            apply_posterior_draw_floor(estimate);
        }
        Ok(Some(estimates))
    }

    /// Execute without re-identification.
    ///
    /// # Errors
    /// Support failure, cancellation, or resource exhaustion.
    pub fn estimate_retained(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<StatisticalStudyResult, IoError> {
        self.publish_retained(ctx, "PreparedStudy<StatisticalPreparedState>::estimate_retained")
    }

    pub(super) fn publish_statistical<T>(
        &self,
        ctx: &ExecutionContext,
        entry: &'static str,
        evaluate: impl FnOnce() -> Result<T, IoError>,
        results: impl FnOnce(&T) -> StatisticalEvidence,
    ) -> Result<T, IoError> {
        self.publish_statistical_in(ctx, entry, |_| evaluate(), results)
    }

    /// [`Self::publish_statistical`] for an evaluation that computes under the context the
    /// entry runs under.
    fn publish_statistical_in<T>(
        &self,
        ctx: &ExecutionContext,
        entry: &'static str,
        evaluate: impl FnOnce(&ExecutionContext) -> Result<T, IoError>,
        results: impl FnOnce(&T) -> StatisticalEvidence,
    ) -> Result<T, IoError> {
        let estimator = self.state.options.estimator;
        let point_cell = match estimator {
            EmpiricalTableEstimator::Learned(_) => ProgramCell::StatisticalLearnedCategorical,
            _ => ProgramCell::StatisticalPlugin,
        };
        let (scoped, point) =
            enter_family(ctx, point_cell, entry, estimation_question(entry, estimator))
                .map_err(antecedent_estimate::EstimationError::from)?;
        let posterior = match estimator {
            EmpiricalTableEstimator::EmpiricalSupportBayesianBootstrap => {
                nested_family(Some(ctx), ProgramCell::StatisticalEmpiricalSupportPosterior)
                    .map(Some)
            }
            EmpiricalTableEstimator::StateSpaceDirichlet => {
                nested_family(Some(ctx), ProgramCell::StatisticalStateSpacePosterior).map(Some)
            }
            _ => Ok(None),
        }
        .map_err(antecedent_estimate::EstimationError::from)?;
        let result = evaluate(&scoped)?;
        #[cfg(not(feature = "evidence-trace"))]
        let _ = (point, posterior, results);
        #[cfg(feature = "evidence-trace")]
        {
            let evidence = results(&result);
            if evidence.point_interval {
                point.returned_interval(antecedent_estimate::PERCENTILE_BOOTSTRAP);
            } else if evidence.point {
                point.returned();
            }
            if let Some(posterior) = posterior {
                if evidence.posterior_interval {
                    posterior.returned_interval(antecedent_estimate::POSTERIOR_EQUAL_TAIL);
                } else if evidence.posterior {
                    posterior.returned();
                }
            }
        }
        Ok(result)
    }

    pub(super) fn publish_retained(
        &self,
        ctx: &ExecutionContext,
        entry: &'static str,
    ) -> Result<StatisticalStudyResult, IoError> {
        self.publish_statistical_in(
            ctx,
            entry,
            |scoped| self.evaluate_retained(scoped),
            |result| StatisticalEvidence::from_results(std::iter::once(result)),
        )
    }

    fn evaluate_retained(&self, ctx: &ExecutionContext) -> Result<StatisticalStudyResult, IoError> {
        for reservation in &self.state.provider_retention {
            reservation.observe_current();
        }
        if self.state.loaded_only {
            return Err(err(
                "transport.samples_not_embedded: refresh with source samples before re-estimating",
            ));
        }
        let mut frozen_ctx = ctx.clone();
        frozen_ctx.rng = antecedent_core::RngFactory::from_seed(self.state.seed);
        let point_options = point_options(self.state.options);
        let requests = if self.state.grid.is_empty() {
            vec![self.state.request.clone()]
        } else {
            self.state
                .grid
                .iter()
                .map(|request| {
                    Assignment::from_pairs(
                        request.iter().map(|(v, x)| (VariableId::from_raw(*v), x.to_value())),
                    )
                })
                .collect()
        };
        let index = if self.state.grid.is_empty() {
            0
        } else {
            self.state
                .grid
                .iter()
                .position(|request| *request == assignments(&self.state.request))
                .ok_or_else(|| err("retained target missing from grid"))?
        };
        let mut estimate = antecedent_estimate::statistical_transport::evaluate_statistical_transport_grid_with_point_laws(
            &self.state.functional,
            &self.state.input,
            &requests,
            self.state.limits,
            &point_options,
            &frozen_ctx,
            &self.state.data,
        )
        .map_err(estimate_err)?
        .remove(index);
        Self::withhold_unearned_percentile(&mut estimate, &self.state.options);
        let bayesian_estimate =
            self.bayesian_estimates(&frozen_ctx, &requests)?.map(|mut rows| rows.remove(index));
        Ok(StatisticalStudyResult {
            reasoning: self.reasoning(true, Some(&estimate), bayesian_estimate.as_ref()),
            estimate,
            bayesian_estimate,
            identities: self.state.identities.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_estimation_question_is_deterministic_and_binds_entry_and_estimator() {
        let base = estimation_question("entry", EmpiricalTableEstimator::Plugin);
        assert_eq!(base, estimation_question("entry", EmpiricalTableEstimator::Plugin));
        assert_ne!(base, estimation_question("other", EmpiricalTableEstimator::Plugin));
        assert_ne!(base, estimation_question("entry", EmpiricalTableEstimator::Dirichlet));
    }
}
