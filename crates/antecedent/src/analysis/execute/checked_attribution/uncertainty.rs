//! Anomaly and distribution-change uncertainty for checked attribution.
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    AttributionProcedure, CausalError, CausalPosterior, CausalQuery, CheckedAttributionOperation,
    Diagnostic, EffectEstimate, ExecutionContext, OverlapPolicy, TableView, TabularData,
    VariableId, admit_posterior_columns, nan_effect, parametric_scm_identification,
};
use antecedent_attribution::distribution_change::PreparedChangeRefit;

#[cfg(test)]
static TEMPORAL_BOUNDED_ANOMALY_DRAWS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// A bound on the abduction and reconstruction for a small linear DAG.
/// The factual tail score reads only the original row and fixed reference. A
/// bootstrap draw can use that score when all its Shapley coalitions can be scored.
struct AnomalyScoreBounds {
    observed: f64,
    center: f64,
    scale: f64,
}

impl AnomalyScoreBounds {
    fn new(
        model: &antecedent_model::CompiledCausalModel,
        data: &TabularData,
        query: &antecedent_core::AnomalyAttributionQuery,
    ) -> Option<Self> {
        use antecedent_core::AnomalyReference;

        let AnomalyReference::Fixed { center, scale } = query.reference else { return None };
        if !(1..=6).contains(&model.n_nodes()) || query.targets.len() != 1 {
            return None;
        }
        let mut observed = 1.0_f64;
        for &variable in model.output_layout.variables.iter() {
            for value in data.float64_values(variable).ok()? {
                if !value.is_finite() {
                    return None;
                }
                observed = observed.max(value.abs());
            }
        }
        Some(Self { observed, center: center.to_f64(), scale: scale.to_f64() })
    }

    fn finishes(
        &self,
        model: &antecedent_model::CompiledCausalModel,
        store: &antecedent_model::CompiledMechanismStore,
    ) -> bool {
        use antecedent_model::MechanismSlot;

        let mut magnitude = self.observed;
        for gather in model.parent_gathers.iter() {
            let MechanismSlot::LinearGaussian { intercept, coeffs, .. } = store.get(gather.child)
            else {
                return false;
            };
            if coeffs.len() != gather.n_parents() || !intercept.is_finite() {
                return false;
            }
            magnitude = magnitude.max(intercept.abs());
            for coefficient in coeffs.iter() {
                if !coefficient.is_finite() {
                    return false;
                }
                magnitude = magnitude.max(coefficient.abs());
            }
        }
        if model.n_nodes() <= 2 {
            let standardized = (16.0 * magnitude * magnitude + self.center.abs()) / self.scale;
            return standardized < f64::MAX.sqrt() / 4.0;
        }
        // For M >= 1 bounding all data and parameters, each factual residual
        // is bounded by (n + 2) M². In topological order, each reconstruction
        // is bounded by M + n M B + residual, where B bounds prior nodes.
        // Iterating the looser recurrence for all nodes also bounds every
        // coalition and leaves room for rounded arithmetic and score deltas.
        let n = f64::from(u32::try_from(model.n_nodes()).unwrap_or(u32::MAX));
        let residual = (n + 2.0) * magnitude * magnitude;
        let mut reconstructed = self.observed.max(residual).max(1.0);
        for _ in 0..model.n_nodes() {
            reconstructed = (n + 2.0) * magnitude * reconstructed + residual;
            if !reconstructed.is_finite() {
                return false;
            }
        }
        let standardized = (reconstructed + self.center.abs()) / self.scale;
        standardized < f64::MAX.sqrt() / 4.0
    }
}

impl CheckedAttributionOperation {
    /// Reuse is scoped to the static path without a budget or observer requiring a fresh refit.
    pub(super) fn can_reuse_static_refits(&self, ctx: &ExecutionContext) -> bool {
        self.lag_aligned.is_none()
            && self.temporal_input.is_none()
            && self.blocks.is_none()
            && ctx.memory_limit_bytes().is_none()
            && ctx.parallelism.max_threads.get() == 1
            && ctx.progress.is_none()
    }

    /// Frequentist mechanism-refit bootstrap of the first target's mean anomaly score:
    /// the point is that mean and the interval its bootstrap standard error.
    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "the bounded operation keeps its execution inputs and resource accounting together"
    )]
    pub(super) fn anomaly_bootstrap(
        &self,
        query: &antecedent_core::AnomalyAttributionQuery,
        data: &TabularData,
        fitted: &crate::gcm::FittedGcm,
        observed_scores: &[antecedent_attribution::AnomalyScores],
        ctx: &ExecutionContext,
    ) -> Result<(EffectEstimate, Option<Diagnostic>), CausalError> {
        let AttributionProcedure::RowBootstrap { replicates } = self.procedure else {
            return Ok((nan_effect(), None));
        };
        let Some(primary) = observed_scores.first() else {
            return Ok((nan_effect(), None));
        };
        let n = data.row_count();
        let n_rows = n.checked_mul(2).ok_or_else(|| CausalError::Resource {
            message: "anomaly bootstrap row count overflow".to_owned(),
        })?;
        let _admitted = super::super::gcm_bootstrap::admit_replicates(ctx, replicates, 1, n_rows)?;
        let unit = vec![1.0_f64; n];
        let point = super::super::attribution_path::dirichlet_weighted_mean(
            &primary.scores,
            &primary.rows,
            &unit,
        );
        // A point-only refit reads the scores and the point, never the bootstrap interval, so
        // it draws no replicates. The admission above is kept so a refused replicate buffer is
        // reported as before; each replicate has its own keyed stream, so no other draw moves.
        if ctx.point_only() {
            let estimate = EffectEstimate::new(
                point,
                f64::NAN,
                antecedent_core::AssumptionSet::default(),
                OverlapPolicy::ExplicitOverride,
            );
            return Ok((estimate, None));
        }
        let computed = std::cell::Cell::new(false);
        let reuse_static = self.can_reuse_static_refits(ctx);
        let bound_temporal = self.temporal_input.is_some()
            && self.lag_aligned.is_some()
            && self.blocks.is_none()
            && ctx.memory_limit_bytes().is_none()
            && ctx.parallelism.max_threads.get() == 1
            && ctx.progress.is_none();
        let compute = || {
            computed.set(true);
            let bounds = ((reuse_static && fitted.model.n_nodes() <= 2) || bound_temporal)
                .then(|| AnomalyScoreBounds::new(&fitted.model, data, query))
                .flatten();
            self.anomaly_bootstrap_accounting(
                query,
                data,
                fitted,
                (primary, bounds),
                replicates,
                ctx,
            )
        };
        // Keep each variant's admission above. Bounded and observed executions
        // still run the draw loop, with its resource checks and progress callbacks.
        let accounting = if reuse_static {
            let cached = crate::analysis::prepared::base_reuse::reuse(
                "static_anomaly_bootstrap",
                |key| {
                    key.debug("graph", &self.graph)
                        .debug("schema", data.schema())
                        .bytes("rows", &data.storage().content_digest())
                        .debug("query", query)
                        .debug("target", &primary.target)
                        .debug("replicates", &replicates)
                        .context(ctx);
                },
                || match compute() {
                    Ok(accounting) if accounting.replicates_ok == Some(replicates) => {
                        Ok(accounting)
                    }
                    incomplete => Err(incomplete),
                },
            );
            match cached {
                Ok(accounting) => accounting,
                Err(incomplete) => incomplete?,
            }
        } else {
            compute()?
        };
        if !computed.get() && ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled {
                stage: super::super::super::stage::STAGE_UNCERTAINTY,
            });
        }
        let mut estimate = EffectEstimate::new(
            point,
            f64::NAN,
            antecedent_core::AssumptionSet::default(),
            OverlapPolicy::ExplicitOverride,
        );
        estimate.uncertainty.bootstrap = accounting;
        let diagnostic = self.bootstrap_disclosure(
            &format!("mean anomaly score of target v{}", primary.target.raw()),
            n,
            &mut estimate,
        );
        Ok((estimate, Some(diagnostic)))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "One sequential bootstrap accounting pass over the anomaly query that shares its locals."
    )]
    fn anomaly_bootstrap_accounting(
        &self,
        query: &antecedent_core::AnomalyAttributionQuery,
        data: &TabularData,
        fitted: &crate::gcm::FittedGcm,
        (primary, bounds): (&antecedent_attribution::AnomalyScores, Option<AnomalyScoreBounds>),
        replicates: u32,
        ctx: &ExecutionContext,
    ) -> Result<antecedent_estimate::BootstrapAccounting, CausalError> {
        let n = data.row_count();
        let registry = crate::gcm::MechanismRegistry::standard();
        let scorer_query = if self.temporal_input.is_some() {
            query.clone()
        } else {
            antecedent_core::AnomalyAttributionQuery::new(query.targets.clone(), query.max_units)
                .with_reference(query.reference)
        };
        let cancelled = || ctx.cancellation.is_cancelled();
        let mut values = Vec::with_capacity(usize::try_from(replicates).unwrap_or(0));
        let mut failed = 0_u32;
        for replicate in 0..replicates {
            if cancelled() {
                return Err(CausalError::Cancelled {
                    stage: super::super::super::stage::STAGE_UNCERTAINTY,
                });
            }
            let mut rng =
                super::super::gcm_bootstrap::replicate_stream(ctx, 0xA110_B007, replicate);
            let counts = self.draw_row_counts(
                n,
                &mut rng,
                self.full_temporal_runs(),
                u64::from(replicate),
                ctx,
            )?;
            let store = match registry.refit_frequency_weighted_polled_kernel(
                &fitted.model,
                data,
                &fitted.assignments,
                &counts,
                &cancelled,
            ) {
                Ok(store) => store,
                Err(_) if cancelled() => {
                    return Err(CausalError::Cancelled {
                        stage: super::super::super::stage::STAGE_UNCERTAINTY,
                    });
                }
                Err(error @ antecedent_model::ModelError::ResourceLimit { .. })
                    if self.temporal_input.is_some() =>
                {
                    return Err(CausalError::from(error));
                }
                Err(_) => {
                    failed += 1;
                    continue;
                }
            };
            if bounds.as_ref().is_some_and(|bounds| bounds.finishes(&fitted.model, &store)) {
                if cancelled() {
                    return Err(CausalError::Cancelled {
                        stage: super::super::super::stage::STAGE_UNCERTAINTY,
                    });
                }
                let value = super::super::attribution_path::dirichlet_weighted_mean(
                    &primary.scores,
                    &primary.rows,
                    &counts,
                );
                #[cfg(test)]
                if self.temporal_input.is_some() {
                    TEMPORAL_BOUNDED_ANOMALY_DRAWS
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if self.temporal_input.is_some() && !value.is_finite() {
                    failed += 1;
                } else {
                    values.push(value);
                }
                continue;
            }
            match self.score_anomalies(
                &fitted.model.clone().with_mechanisms(store),
                data,
                &scorer_query,
                ctx,
            ) {
                Ok(draw_scores) => {
                    // The resampled population's mean score: the replicate's row counts
                    // weight the per-row scores, as the Dirichlet weights do on the
                    // Bayesian cell.
                    let value = draw_scores
                        .iter()
                        .find(|score| score.target == primary.target)
                        .map_or(f64::NAN, |score| {
                            super::super::attribution_path::dirichlet_weighted_mean(
                                &score.scores,
                                &score.rows,
                                &counts,
                            )
                        });
                    if self.temporal_input.is_some() && !value.is_finite() {
                        failed += 1;
                    } else {
                        values.push(value);
                    }
                }
                Err(_) if cancelled() => {
                    return Err(CausalError::Cancelled {
                        stage: super::super::super::stage::STAGE_UNCERTAINTY,
                    });
                }
                Err(error @ (CausalError::Cancelled { .. } | CausalError::Resource { .. }))
                    if self.temporal_input.is_some() =>
                {
                    return Err(error);
                }
                Err(_) => failed += 1,
            }
        }
        Ok(super::super::gcm_bootstrap::accounting(&values, failed, replicates))
    }

    /// Frequentist mechanism-refit bootstrap of the total distribution change: each
    /// replicate draws row counts within each population and refits both.
    #[allow(
        clippy::too_many_lines,
        reason = "one linear sequence of steps that reads top to bottom"
    )]
    pub(super) fn change_bootstrap(
        &self,
        query: &antecedent_core::ChangeAttributionQuery,
        data: &TabularData,
        model: &crate::gcm::CompiledCausalModel,
        options: &antecedent_attribution::DistributionChangeOptions,
        ctx: &ExecutionContext,
    ) -> Result<Option<(antecedent_estimate::BootstrapAccounting, Diagnostic)>, CausalError> {
        let AttributionProcedure::RowBootstrap { replicates } = self.procedure else {
            return Ok(None);
        };
        let baseline_rows = antecedent_attribution::resolve_rows(data, &query.baseline)
            .map_err(CausalError::rejected)?;
        let comparison_rows = antecedent_attribution::resolve_rows(data, &query.comparison)
            .map_err(CausalError::rejected)?;
        let baseline_n = baseline_rows.len();
        let comparison_n = comparison_rows.len();
        let baseline_runs = self.selected_temporal_runs(&baseline_rows, ctx)?;
        let comparison_runs = self.selected_temporal_runs(&comparison_rows, ctx)?;
        let rows = baseline_n.checked_add(comparison_n).ok_or_else(|| CausalError::Resource {
            message: "change bootstrap row count overflow".to_owned(),
        })?;
        let _admitted = super::super::gcm_bootstrap::admit_replicates(ctx, replicates, 1, rows)?;
        // A point-only refit reads the attribution and its total, never the bootstrap interval,
        // so it draws no replicates; each replicate has its own keyed stream.
        if ctx.point_only() {
            return Ok(None);
        }
        let mut totals = Vec::with_capacity(usize::try_from(replicates).unwrap_or(0));
        let mut failed = 0_u32;
        let reuse_static = self.can_reuse_static_refits(ctx);
        let mut prepared = None;
        for replicate in 0..replicates {
            if ctx.cancellation.is_cancelled() {
                return Err(CausalError::Cancelled {
                    stage: super::super::super::stage::STAGE_UNCERTAINTY,
                });
            }
            let mut rng =
                super::super::gcm_bootstrap::replicate_stream(ctx, 0xC4A6_B007, replicate);
            let baseline_counts = self.draw_row_counts(
                baseline_n,
                &mut rng,
                baseline_runs
                    .as_ref()
                    .map(super::super::temporal_attribution::SelectedRuns::ranges),
                antecedent_core::derive_stream(u64::from(replicate), 0),
                ctx,
            )?;
            let comparison_counts = self.draw_row_counts(
                comparison_n,
                &mut rng,
                comparison_runs
                    .as_ref()
                    .map(super::super::temporal_attribution::SelectedRuns::ranges),
                antecedent_core::derive_stream(u64::from(replicate), 1),
                ctx,
            )?;
            let draw = if reuse_static {
                let run_refit = |refit: &PreparedChangeRefit<'_>| {
                    refit.refit(&baseline_counts, &comparison_counts, ctx)
                };
                match &prepared {
                    Some(refit) => run_refit(refit),
                    None => PreparedChangeRefit::new(model, data, query, options)
                        .and_then(|refit| run_refit(prepared.insert(refit))),
                }
            } else {
                self.change_attribution(
                    model,
                    data,
                    query,
                    options,
                    Some(antecedent_attribution::PopulationRefit::Counts {
                        baseline: &baseline_counts,
                        comparison: &comparison_counts,
                    }),
                    ctx,
                )
            };
            match draw {
                Ok(draw) => totals.push(draw.total_change),
                Err(_) if ctx.cancellation.is_cancelled() => {
                    return Err(CausalError::Cancelled {
                        stage: super::super::super::stage::STAGE_UNCERTAINTY,
                    });
                }
                Err(
                    error @ (antecedent_attribution::AttributionError::Cancelled
                    | antecedent_attribution::AttributionError::Budget { .. }),
                ) if self.temporal_input.is_some() => return Err(CausalError::from(error)),
                Err(antecedent_attribution::AttributionError::Model(
                    error @ antecedent_model::ModelError::ResourceLimit { .. },
                )) if self.temporal_input.is_some() => return Err(CausalError::from(error)),
                Err(_) => failed += 1,
            }
        }
        let accounting = super::super::gcm_bootstrap::accounting(&totals, failed, replicates);
        let diagnostic = match &self.lag_aligned {
            Some(_) => super::super::gcm_bootstrap::bootstrap_diagnostic_over(
                "total distribution change",
                &format!(
                    "v2 run-aware circular-block bootstrap (nominal block {}; disconnected segments use derived streams and wrap only within their own run)",
                    self.temporal_block_length(baseline_n.min(comparison_n))
                ),
                &accounting,
            ),
            None => super::super::gcm_bootstrap::bootstrap_diagnostic(
                "total distribution change",
                &accounting,
            ),
        };
        Ok(Some((accounting, diagnostic)))
    }

    pub(super) fn anomaly_posterior(
        &self,
        query: &antecedent_core::AnomalyAttributionQuery,
        data: &TabularData,
        fitted: &crate::gcm::FittedGcm,
        observed_scores: &[antecedent_attribution::AnomalyScores],
        outcome: VariableId,
        ctx: &ExecutionContext,
    ) -> Result<Option<CausalPosterior>, CausalError> {
        let AttributionProcedure::SharedDirichletRowWeights { draws } = self.procedure else {
            return Ok(None);
        };
        let _admitted = admit_posterior_columns(ctx, draws, observed_scores.len())?;
        let mut columns = observed_scores
            .iter()
            .map(|score| {
                (format!("mean_anomaly_score[{}]", score.target.raw()), Vec::with_capacity(draws))
            })
            .collect::<Vec<_>>();
        // The per-row IT scores and the scored rows depend only on the data, the reference
        // and the resolved unit rows, never on the mechanisms (`score_anomalies_grouped`), so a
        // per-draw mechanism refit and rescoring would reproduce them every draw. The observed
        // scores serve every draw unless `execute_anomaly` scored them under another query
        // (the full query on a lag-aligned unfolding outside a series run); the draws' rows are
        // then scored once on the fitted model.
        let scorer_query = if self.temporal_input.is_some() {
            query.clone()
        } else {
            antecedent_core::AnomalyAttributionQuery::new(query.targets.clone(), query.max_units)
                .with_reference(query.reference)
        };
        let observed_query = if self.lag_aligned.is_some() { query } else { &scorer_query };
        let rescored;
        let draw_scores = if *observed_query == scorer_query {
            observed_scores
        } else {
            rescored = self.score_anomalies(&fitted.model, data, &scorer_query, ctx)?;
            if rescored.len() != columns.len() {
                return Err(CausalError::Compile {
                    message: "Bayesian anomaly draw changed target set".into(),
                });
            }
            &rescored[..]
        };
        let mut rng = ctx.rng.stream_for(antecedent_core::StreamDomain::Attribution, 0xA110_7A7E);
        for replicate in 0..draws {
            if ctx.cancellation.is_cancelled() {
                return Err(CausalError::Cancelled {
                    stage: super::super::super::stage::STAGE_ESTIMATE_POINT,
                });
            }
            let weights = self.draw_row_weights(
                data.row_count(),
                &mut rng,
                self.full_temporal_runs(),
                replicate as u64,
                ctx,
            )?;
            for (column, score) in columns.iter_mut().zip(draw_scores) {
                // Bayesian bootstrap of the mean anomaly score under the shared Dirichlet
                // row weights, for both references: the factual scores do not depend on the
                // mechanisms, so an unweighted mean would be identical every draw (a
                // degenerate posterior). See `execute_anomaly` for the full rationale.
                column.1.push(super::super::attribution_path::dirichlet_weighted_mean(
                    &score.scores,
                    &score.rows,
                    &weights,
                ));
            }
        }
        let identification = if self.temporal_input.is_some() {
            self.cache.identification.clone()
        } else {
            parametric_scm_identification(
                CausalQuery::AnomalyAttribution(query.clone()),
                outcome,
                outcome,
            )
            .0
        };
        Ok(Some(super::super::attribution_path::attribution_posterior(
            columns,
            identification.required_assumptions,
            identification.status,
            super::super::ANOMALY_DIRICHLET_BACKEND,
            false,
        )?))
    }

    pub(super) fn change_posterior(
        &self,
        query: &antecedent_core::ChangeAttributionQuery,
        data: &TabularData,
        model: &crate::gcm::CompiledCausalModel,
        options: &antecedent_attribution::DistributionChangeOptions,
        ctx: &ExecutionContext,
    ) -> Result<Option<CausalPosterior>, CausalError> {
        let AttributionProcedure::SharedDirichletRowWeights { draws } = self.procedure else {
            return Ok(None);
        };
        let posterior_columns =
            self.change_posterior_columns(query, data, model, options, draws, ctx)?;
        let identification = if self.temporal_input.is_some() {
            self.cache.identification.clone()
        } else {
            parametric_scm_identification(
                CausalQuery::ChangeAttribution(query.clone()),
                query.outcome,
                query.outcome,
            )
            .0
        };
        Ok(Some(super::super::attribution_path::attribution_posterior(
            posterior_columns,
            identification.required_assumptions,
            identification.status,
            super::super::CHANGE_DIRICHLET_BACKEND,
            true,
        )?))
    }

    /// The posterior columns of a Dirichlet row-weight bootstrap of the distribution change:
    /// the total first, then one column per component, one weight vector per population per
    /// draw.
    fn change_posterior_columns(
        &self,
        query: &antecedent_core::ChangeAttributionQuery,
        data: &TabularData,
        model: &crate::gcm::CompiledCausalModel,
        options: &antecedent_attribution::DistributionChangeOptions,
        draws: usize,
        ctx: &ExecutionContext,
    ) -> Result<Vec<(String, Vec<f64>)>, CausalError> {
        let baseline_rows = antecedent_attribution::resolve_rows(data, &query.baseline)
            .map_err(CausalError::rejected)?;
        let comparison_rows = antecedent_attribution::resolve_rows(data, &query.comparison)
            .map_err(CausalError::rejected)?;
        let baseline_n = baseline_rows.len();
        let comparison_n = comparison_rows.len();
        let baseline_runs = self.selected_temporal_runs(&baseline_rows, ctx)?;
        let comparison_runs = self.selected_temporal_runs(&comparison_rows, ctx)?;
        let mut rng = ctx.rng.stream_for(antecedent_core::StreamDomain::Attribution, 0xC4A6_7A7E);
        let _totals_admitted = admit_posterior_columns(ctx, draws, 1)?;
        let mut component_admitted = None;
        let mut components: Option<Vec<(String, Vec<f64>)>> = None;
        let mut totals = Vec::with_capacity(draws);
        let reuse_static = self.can_reuse_static_refits(ctx);
        let mut prepared = None;
        for replicate in 0..draws {
            if ctx.cancellation.is_cancelled() {
                return Err(CausalError::Cancelled {
                    stage: super::super::super::stage::STAGE_ESTIMATE_POINT,
                });
            }
            let baseline_weights = self.draw_row_weights(
                baseline_n,
                &mut rng,
                baseline_runs
                    .as_ref()
                    .map(super::super::temporal_attribution::SelectedRuns::ranges),
                antecedent_core::derive_stream(replicate as u64, 0),
                ctx,
            )?;
            let comparison_weights = self.draw_row_weights(
                comparison_n,
                &mut rng,
                comparison_runs
                    .as_ref()
                    .map(super::super::temporal_attribution::SelectedRuns::ranges),
                antecedent_core::derive_stream(replicate as u64, 1),
                ctx,
            )?;
            let draw = if reuse_static {
                let run_refit = |refit: &PreparedChangeRefit<'_>| {
                    refit.refit_row_weights(&baseline_weights, &comparison_weights, ctx)
                };
                match &prepared {
                    Some(refit) => run_refit(refit),
                    None => PreparedChangeRefit::new(model, data, query, options)
                        .and_then(|refit| run_refit(prepared.insert(refit))),
                }
            } else {
                self.change_attribution(
                    model,
                    data,
                    query,
                    options,
                    Some(antecedent_attribution::PopulationRefit::RowWeights {
                        baseline: &baseline_weights,
                        comparison: &comparison_weights,
                    }),
                    ctx,
                )
            }
            .map_err(CausalError::rejected)?;
            totals.push(draw.total_change);
            let columns = components.get_or_insert_with(|| {
                draw.contributions
                    .iter()
                    .map(|c| {
                        (
                            format!("component[{}]", c.component.variable().raw()),
                            Vec::with_capacity(draws),
                        )
                    })
                    .collect()
            });
            if draw.contributions.len() != columns.len() {
                return Err(CausalError::Compile {
                    message: "Bayesian change attribution draw changed component set".into(),
                });
            }
            if component_admitted.is_none() {
                // The component count is known once the first draw returns.
                component_admitted = Some(admit_posterior_columns(ctx, draws, columns.len())?);
            }
            for (column, component) in columns.iter_mut().zip(draw.contributions.iter()) {
                column.1.push(component.contribution);
            }
        }
        let mut posterior_columns = vec![("total_change".to_owned(), totals)];
        posterior_columns.extend(components.unwrap_or_default());
        Ok(posterior_columns)
    }
}

#[cfg(test)]
mod tests {
    use crate::analysis::prepared::base_reuse::served;
    use antecedent_core::ExecutionContext;

    #[test]
    fn temporal_bounded_anomaly_draws_match_full_rescoring() {
        use antecedent_core::{
            AnomalyAttributionQuery, AnomalyReference, CausalQuery, Lag, VariableId,
        };
        use antecedent_graph::{TemporalDag, ensure_lagged};
        use std::sync::atomic::Ordering;

        let x: Vec<f64> = (0..100).map(|i| f64::from((i * 13) % 29) / 8.0).collect();
        let y: Vec<f64> = (0..100)
            .map(|i: usize| {
                1.0 + 1.3 * x[i.saturating_sub(1)]
                    + f64::from(u32::try_from((i * 7) % 19).unwrap()) / 9.0
            })
            .collect();
        let data = antecedent_data::TimeSeriesData::from_f64_columns(
            [("x", x.as_slice()), ("y", y.as_slice())],
            1,
        )
        .unwrap();
        let mut graph = TemporalDag::empty();
        let parent = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
        let child =
            ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        graph.insert_directed(parent, child).unwrap();
        let study = crate::Study::series(data)
            .graph(graph)
            .query(CausalQuery::AnomalyAttribution(
                AnomalyAttributionQuery::new([VariableId::from_raw(1)], 1_000_000)
                    .with_reference(AnomalyReference::fixed(1.0, 3.0)),
            ))
            .inference(crate::InferenceMode::Frequentist)
            .refute(crate::RefuteSuite::None)
            .bootstrap_replicates(8)
            .build()
            .unwrap();
        let before = super::TEMPORAL_BOUNDED_ANOMALY_DRAWS.load(Ordering::Relaxed);
        let fast = study.run(&ExecutionContext::for_tests(31)).unwrap();
        let after = super::TEMPORAL_BOUNDED_ANOMALY_DRAWS.load(Ordering::Relaxed);
        assert!(after > before, "the guarded temporal shortcut must actually run");
        let reference =
            study.run(&ExecutionContext::for_tests(31).with_memory_limit(Some(1 << 30))).unwrap();
        assert_eq!(
            fast.estimate().as_effect().unwrap().uncertainty.bootstrap,
            reference.estimate().as_effect().unwrap().uncertainty.bootstrap
        );
        assert_eq!(fast.anomaly(), reference.anomaly());
        assert_eq!(fast.unit(), reference.unit());
        assert_eq!(fast.statement_units(), reference.statement_units());
        assert_eq!(fast.measurement(), reference.measurement());
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "the same fixture checks exact samples, publication ownership and replay together"
    )]
    fn static_anomaly_variants_share_the_bootstrap_and_keep_their_publication() {
        use antecedent_core::{AnomalyAttributionQuery, AnomalyReference, CausalQuery, VariableId};
        use antecedent_graph::{Dag, DenseNodeId};

        let input: Vec<f64> = (0..64).map(|row| f64::from(row % 13) / 7.0).collect();
        let outcome: Vec<f64> = input
            .iter()
            .zip(0..64)
            .map(|(value, row)| 2.0 * value + f64::from((row * 7) % 17) / 9.0)
            .collect();
        let data = antecedent_data::TabularData::from_f64_columns([
            ("input", input.as_slice()),
            ("outcome", outcome.as_slice()),
        ])
        .unwrap();
        let mut graph = Dag::with_variables(2);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let query = AnomalyAttributionQuery::new([VariableId::from_raw(1)], 64)
            .with_reference(AnomalyReference::fixed(1.0, 2.0));
        let fitted = crate::gcm::fit_gcm_internal(graph.clone(), &data).unwrap();
        let bounds = super::AnomalyScoreBounds::new(&fitted.model, &data, &query).unwrap();
        assert!(bounds.finishes(&fitted.model, &fitted.model.mechanisms));
        let extreme = fitted
            .model
            .mechanisms
            .with_replaced(
                DenseNodeId::from_raw(1),
                antecedent_model::MechanismSlot::LinearGaussian {
                    intercept: 0.0,
                    coeffs: [f64::MAX].into(),
                    sigma: 1.0,
                },
            )
            .unwrap();
        assert!(!bounds.finishes(&fitted.model, &extreme));
        let study = |accepted, suite| {
            let study = crate::Study::tabular(data.clone());
            let study = if accepted {
                study.graph(crate::AcceptedGraph::from(graph.clone()))
            } else {
                study.graph(graph.clone())
            };
            study
                .query(CausalQuery::AnomalyAttribution(query.clone()))
                .bootstrap_replicates(100)
                .refute(suite)
                .build()
                .unwrap()
        };
        let ctx = ExecutionContext::for_tests(31);
        let explicit = study(false, crate::RefuteSuite::None);
        let accepted = study(true, crate::RefuteSuite::Cheap);
        let prepared = explicit.prepare_deferred(&ctx).unwrap();
        prepared.run_sharing_base(&explicit, &ctx).unwrap();
        let before = served();
        let cached = prepared.run_sharing_base(&accepted, &ctx).unwrap();
        assert!(served() > before, "the accepted graph reuses the explicit graph's draws");
        let reference_ctx = ExecutionContext::for_tests(31).with_memory_limit(Some(1 << 30));
        let direct = accepted.run(&reference_ctx).unwrap();
        let scalars = |result: &crate::StudyResult| {
            let estimate = result.estimate().as_effect().unwrap();
            let bootstrap = estimate.uncertainty.bootstrap;
            assert_eq!(bootstrap.replicates_ok, Some(100));
            (estimate.ate.to_bits(), bootstrap.se.unwrap().to_bits(), bootstrap)
        };
        assert_eq!(scalars(&cached), scalars(&direct));
        assert_eq!(cached.support_status(), direct.support_status());
        assert_eq!(cached.unit(), direct.unit());
        assert_eq!(cached.measurement(), direct.measurement());
        assert_eq!(cached.statement_units(), direct.statement_units());
        let contract = accepted.inspect().unwrap();
        assert_eq!(
            format!("{:?}", cached.calibration_bases(&contract).unwrap()),
            format!("{:?}", direct.calibration_bases(&contract).unwrap()),
        );
        assert_eq!(cached.anomaly(), direct.anomaly());

        let receiver = accepted.prepare_deferred(&ctx).unwrap();
        receiver.estimate(&data, &ctx).unwrap();
        let shared_result = receiver.estimate(&data, &ctx).unwrap();
        let fresh_receiver = accepted.prepare_deferred(&ctx).unwrap();
        let fresh_result = fresh_receiver.estimate(&data, &ctx).unwrap();
        assert_eq!(
            receiver.contract_for_result(&shared_result).unwrap().identities,
            receiver.contract_for_result(&fresh_result).unwrap().identities,
        );
        let replay = |result| {
            let artifact =
                receiver.encode_contracted_result(result, "static-anomaly", &ctx).unwrap();
            antecedent_io::replay_analysis_result(&artifact).unwrap()
        };
        let shared_replay = replay(&shared_result);
        let fresh_replay = replay(&fresh_result);
        assert_eq!(shared_replay.acceptance.unresolved, fresh_replay.acceptance.unresolved);
        assert_eq!(
            shared_replay.acceptance.accepts_as_replayed_program(),
            fresh_replay.acceptance.accepts_as_replayed_program(),
        );
        assert_eq!(scalars(&shared_result), scalars(&fresh_result));

        let cancelled = ExecutionContext::for_tests(31);
        cancelled.cancellation.cancel();
        assert!(matches!(
            prepared.run_sharing_base(&accepted, &cancelled),
            Err(crate::CausalError::Cancelled { .. }),
        ));
    }
}
