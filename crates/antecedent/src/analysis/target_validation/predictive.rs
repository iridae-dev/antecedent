//! Prior-sensitivity and posterior-predictive target checks.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    Arc, CausalRng, DenseLinearAlgebra, ExecutionContext, FaerBackend, InferenceMode,
    LeastSquaresWorkspace, Modal, PanelData, PanelUnit, PosteriorPredictiveTarget, PreparedRefit,
    PreparedTargetData, PriorSensitivityTarget, TableView, TargetRefitError,
    TargetRefutationReport, TargetRefuterKind, TimeSeriesData, ValidationError, admit_target_cells,
    data_failed, gram_cholesky_factor, max_graph_lag, posterior_predictive_target_check,
    prior_sensitivity_target_check, refuter_outcome, sample_gamma, scale_prior_deviations,
    series_with, shuffle, target_refuter_stream, unsupported,
};

impl PreparedRefit<'_> {
    /// Prior sensitivity through the compiler: the study prepared under each alternative
    /// isotropic prior scale, the posterior of the whole target read back from each.
    pub(super) fn prior_sensitivity(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<TargetRefutationReport, TargetRefitError> {
        let InferenceMode::Bayesian(config) = &self.study().settings.inference else {
            return Err(unsupported(
                "prior sensitivity reads a posterior; the study is frequentist",
                "prepare the study with Bayesian inference",
            ));
        };
        // A posterior that reads no prior (a Rubin or Dirichlet row-weight bootstrap) draws the
        // same posterior under every alternative prior: a rerun is no prior-sensitivity
        // evidence, and validation reports the check as not applicable.
        if !crate::analysis::execute::bayesian_posterior_reads_prior(self.study(), self.result) {
            return Err(unsupported(
                "the estimator's posterior reads no prior, so there is no prior to perturb",
                "use a posterior route with an actually varied coefficient prior",
            ));
        }
        let baseline = self.target_draws(self.result).ok_or_else(|| {
            unsupported(
                "the result retains no posterior draws of its whole target",
                "a Bayesian route that retains target draws",
            )
        })?;
        let mut alternatives: Vec<(Arc<str>, Vec<f64>)> = Vec::new();
        for &factor in &self.options.prior_scale_factors {
            if !(factor.is_finite() && factor > 0.0) {
                continue;
            }
            let mut study = self.study().clone();
            let mut alternative = config.clone();
            // An explicit coefficient prior has no single scale: its Gaussian coefficient
            // standard deviations are multiplied by `factor` around their own means (variances
            // by `factor^2`), the same perturbation the isotropic scale undergoes.
            // A prior hydrated from a posterior artifact, or composed from external sources,
            // exists only once the design is bound, so its variances are scaled where the route
            // resolves it (`prior_variance_multiplier`), not here.
            match &config.prior {
                Some(prior) => alternative.prior = Some(scale_prior_deviations(prior, factor)?),
                None if config.prior_artifact.is_some() || config.external_compose.is_some() => {
                    alternative.prior_variance_multiplier = Some(factor * factor);
                }
                None => alternative.prior_scale *= factor,
            }
            study.settings.inference = InferenceMode::Bayesian(alternative);
            let refitted =
                Self::compile_and_run(study, &self.modal_data(), ctx).map_err(|error| {
                    unsupported(
                        format!("the study under prior scale x{factor} did not run: {error}"),
                        "a Bayesian route whose prior scale can be varied",
                    )
                })?;
            let draws = self.target_draws(&refitted).ok_or_else(|| {
                unsupported(
                    "the refit under the alternative prior retains no target draws",
                    "a Bayesian route that retains target draws",
                )
            })?;
            alternatives.push((Arc::from(format!("prior_scale x{factor}")), draws));
        }
        if alternatives.is_empty() {
            return Err(unsupported("no alternative prior scale was declared", "declare one"));
        }
        prior_sensitivity_target_check(&PriorSensitivityTarget {
            target: &self.target,
            baseline: &baseline,
            alternatives: &alternatives,
            tolerance: self.options.prior_shift_tolerance,
        })
        .map_err(refuter_outcome)
    }

    /// Posterior-predictive check of the target through the compiler, under a reference outcome
    /// model of the treatment and adjustment set that follows the outcome's type.
    ///
    /// A continuous outcome has the linear-Gaussian reference model: for each draw
    /// `(β_s, σ_s)` of its reference posterior the program is run on the noiseless outcome
    /// `μ_s = Xβ_s` (the target of the draw) and on a replicated outcome `μ_s + σ_s ε`.
    ///
    /// A discrete outcome (declared binary, count, categorical or ordinal, or observed as
    /// binary or count: [`crate::analysis::execute::discrete_outcome_kind`]) has the empirical
    /// conditional law of the outcome given each cell of the treatment and adjustment set, its
    /// cells' posterior drawn by Dirichlet resampling (Bayesian-bootstrap row weights, the law
    /// the discrete estimators use). For each draw `p_s` the program is run on the outcome
    /// that gives each cell's rows the levels of `p_s` in proportion (largest remainder, the
    /// target of the draw) and on a replicate drawing each row's level from `p_s`. Replicates
    /// take only levels observed in the row's cell.
    ///
    /// In both, the observed target is compared with the replicated ones.
    pub(super) fn posterior_predictive(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<TargetRefutationReport, TargetRefitError> {
        let PreparedTargetData::Tabular(data) = self.data else {
            return self.posterior_predictive_lagged(ctx);
        };
        let (thetas, replicated) = self.tabular_predictive_replicates(data, ctx)?;
        posterior_predictive_target_check(&PosteriorPredictiveTarget {
            target: &self.target,
            observed: &self.original,
            draws: &thetas,
            replicated: &replicated,
            alpha: self.alpha,
        })
        .map_err(refuter_outcome)
    }

    /// The target of every reference-model draw and of its replicated outcome, on a table:
    /// the draws [`Self::posterior_predictive`] compares the observed target with.
    #[allow(
        clippy::too_many_lines,
        reason = "the fit, its Cholesky factor and the draws share one reference design in sequence"
    )]
    pub(super) fn tabular_predictive_replicates(
        &self,
        data: &antecedent_data::TabularData,
        ctx: &ExecutionContext,
    ) -> Result<(Vec<f64>, Vec<f64>), TargetRefitError> {
        let storage = data.storage();
        if storage.analysis_mask().is_some() || storage.weights().is_some() {
            return Err(unsupported(
                "the reference outcome model replicates an unmasked, unweighted table",
                "refute the unmasked table",
            ));
        }
        let mut ids = vec![self.treatment];
        ids.extend(self.reference_covariates());
        let mut columns = Vec::with_capacity(ids.len());
        for id in &ids {
            columns.push(Self::column_of(storage, *id)?);
        }
        let y = Self::column_of(storage, self.outcome)?;
        let n = y.len();
        let run = |outcome: Arc<[f64]>| -> Result<Vec<f64>, TargetRefitError> {
            let table = data.with_replaced_float(self.outcome, outcome).map_err(data_failed)?;
            self.reestimate(&Modal::Tabular(table), ctx).map_err(|error| match error {
                TargetRefitError::Failed(error) => unsupported(
                    format!("the program did not run on a reference-model replicate: {error}"),
                    "a route that admits replicated outcomes",
                ),
                other @ TargetRefitError::Unsupported { .. } => other,
            })
        };
        if outcome_is_discrete(&[data as &dyn TableView], self.outcome) {
            if y.iter().chain(columns.iter().copied().flatten()).any(|v| !v.is_finite()) {
                return Err(unsupported(
                    "the discrete reference outcome law needs complete float columns",
                    "resolve missing values first",
                ));
            }
            // The reference law of the outcome conditions on what the program's own outcome
            // fit reads (the estimator's cells), so the target recomputed on a draw of the law
            // is the target of the fit; where no fit is recorded, on the reference covariates.
            let fit_columns: Option<Vec<&[f64]>> =
                self.outcome_fit_reads(data, ctx).and_then(|reads| {
                    reads.iter().map(|id| Self::column_of(storage, *id).ok()).collect()
                });
            let conditioning: Vec<&[f64]> = fit_columns.unwrap_or_else(|| columns.clone());
            if conditioning.iter().any(|column| column.iter().any(|v| !v.is_finite())) {
                return Err(unsupported(
                    "the discrete reference outcome law needs complete float columns",
                    "resolve missing values first",
                ));
            }
            let reference = DiscreteReference::with_keys(y, |row, key| {
                key.extend(conditioning.iter().map(|column| level_key(column[row])));
            });
            return self.discrete_predictive_draws(&reference, ctx, |values| run(values.into()));
        }
        let p = ids.len() + 1;
        if n <= p + 2 || y.iter().chain(columns.iter().copied().flatten()).any(|v| !v.is_finite()) {
            return Err(unsupported(
                "the reference outcome model needs complete float columns and more rows than \
                 parameters",
                "resolve missing values first",
            ));
        }
        let mut design = vec![1.0; n];
        for column in &columns {
            design.extend_from_slice(column);
        }
        let fit = FaerBackend
            .least_squares(&design, n, p, y, &mut LeastSquaresWorkspace::default())
            .map_err(|error| {
                unsupported(
                    format!("the reference outcome regression could not be fit: {error}"),
                    "a full-rank reference design",
                )
            })?;
        let l = gram_cholesky_factor(
            &design,
            n,
            p,
            "the treatment and adjustment design is rank deficient",
        )?;
        let k = self.target.dimension();
        let draws_wanted = (self.replicates as usize).max(k + 2);
        let _lease = admit_target_cells(ctx, draws_wanted.saturating_mul(2), n)?;
        let mut thetas = Vec::with_capacity(draws_wanted * k);
        let mut replicated = Vec::with_capacity(draws_wanted * k);
        let dof = (n - p) as f64;
        for s in 0..draws_wanted {
            if ctx.cancellation.is_cancelled() {
                return Err(TargetRefitError::Failed(ValidationError::Cancelled));
            }
            let mut rng = target_refuter_stream(
                TargetRefuterKind::PosteriorPredictive,
                u32::try_from(s).unwrap_or(u32::MAX),
                ctx,
            );
            let chi2 = sample_gamma(dof / 2.0, 0.5, &mut rng);
            let sigma = (fit.rss / chi2.max(f64::MIN_POSITIVE)).sqrt();
            // β = β̂ + σ L⁻ᵀ z.
            let z: Vec<f64> =
                (0..p).map(|_| antecedent_kernels::standard_normal(&mut rng)).collect();
            let mut w = z;
            for i in (0..p).rev() {
                let mut acc = w[i];
                for q in (i + 1)..p {
                    acc -= l[q * p + i] * w[q];
                }
                w[i] = acc / l[i * p + i];
            }
            let beta: Vec<f64> =
                fit.coefficients.iter().zip(&w).map(|(b, w)| b + sigma * w).collect();
            let mean: Vec<f64> =
                (0..n).map(|r| (0..p).map(|c| design[c * n + r] * beta[c]).sum()).collect();
            let noisy: Arc<[f64]> = mean
                .iter()
                .map(|m| m + sigma * antecedent_kernels::standard_normal(&mut rng))
                .collect();
            thetas.extend(run(mean.into())?);
            replicated.extend(run(noisy)?);
        }
        Ok((thetas, replicated))
    }

    /// Posterior-predictive check on a series or the units of a panel, under a reference outcome
    /// model that carries the lag structure the route's graph declares: the outcome regressed on
    /// the treatment, the adjustment set and its own `L` previous values (`L` the longest lag of
    /// the graph, at least one), pooled over units. Each draw of its reference posterior replaces
    /// every unit's outcome by the model's recursion with no noise (the target of the draw) and
    /// with simulated noise (a replicate), the first `L` periods of a unit staying as observed,
    /// and the compiled program is re-run on both.
    ///
    /// A discrete outcome (as in [`Self::posterior_predictive`]) instead has the empirical
    /// conditional law of the outcome at each period given the cell of the treatment and
    /// adjustment covariates at every lag the graph spans and the outcome's own observed `L`
    /// previous values, pooled over units, its cells' posterior drawn by Dirichlet resampling.
    /// Each period is replicated one step ahead from its observed history, so every cell a
    /// replicate is drawn from was observed; the first `L` periods stay as observed.
    #[allow(
        clippy::too_many_lines,
        clippy::needless_range_loop,
        clippy::cast_precision_loss,
        reason = "the pooled lagged design, its Cholesky factor and the recursive draws share one reference model in sequence"
    )]
    fn posterior_predictive_lagged(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<TargetRefutationReport, TargetRefitError> {
        let units: Vec<&TimeSeriesData> = match self.data {
            PreparedTargetData::Series(series) => vec![series],
            PreparedTargetData::Panel(panel) => panel.units().iter().map(|u| &u.series).collect(),
            PreparedTargetData::MultiEnv(environments) => {
                environments.environments().iter().collect()
            }
            PreparedTargetData::Tabular(_) => {
                return Err(unsupported("a table has no lag structure", "a series or panel"));
            }
        };
        let lags = max_graph_lag(self.study()).max(1);
        let mut ids = vec![self.treatment];
        ids.extend(self.reference_covariates());
        // The reference model is an autoregressive distributed-lag regression: the outcome on its
        // own lags and on the treatment and the adjustment covariates at every lag the graph
        // spans, so a treatment read at an earlier period (a pulse at a lag) is in the model the
        // target is recomputed under, not only its contemporaneous value.
        let width = lags + 1;
        let y_base = ids.len() * width;
        let p = y_base + 1 + lags;
        let mut outcomes: Vec<&[f64]> = Vec::with_capacity(units.len());
        let mut covariates: Vec<Vec<&[f64]>> = Vec::with_capacity(units.len());
        let mut rows = 0_usize;
        for unit in &units {
            let storage = unit.storage();
            if storage.analysis_mask().is_some() || storage.weights().is_some() {
                return Err(unsupported(
                    "the reference outcome model replicates unmasked, unweighted series",
                    "refute the unmasked series",
                ));
            }
            let y = Self::column_of(storage, self.outcome)?;
            let mut columns = Vec::with_capacity(ids.len());
            for id in &ids {
                columns.push(Self::column_of(storage, *id)?);
            }
            if y.len() <= lags
                || y.iter().chain(columns.iter().copied().flatten()).any(|v| !v.is_finite())
            {
                return Err(unsupported(
                    "the reference outcome model needs complete float columns longer than the lag",
                    "resolve missing values first",
                ));
            }
            rows += y.len() - lags;
            outcomes.push(y);
            covariates.push(columns);
        }
        let run = |paths: Vec<Arc<[f64]>>| -> Result<Vec<f64>, TargetRefitError> {
            let mut replaced = Vec::with_capacity(units.len());
            for (unit, path) in units.iter().zip(paths) {
                replaced.push(series_with(unit, &[(self.outcome, path)], None, None)?);
            }
            let modal = match self.data {
                PreparedTargetData::Panel(panel) => {
                    let mut members = Vec::with_capacity(replaced.len());
                    for (unit, series) in panel.units().iter().zip(replaced) {
                        members.push(PanelUnit { unit_id: unit.unit_id, series });
                    }
                    Modal::Panel(PanelData::try_new(members).map_err(data_failed)?)
                }
                PreparedTargetData::MultiEnv(_) => Modal::MultiEnv(
                    antecedent_data::MultiEnvironmentData::try_new(replaced)
                        .map_err(data_failed)?,
                ),
                _ => Modal::Series(replaced.remove(0)),
            };
            self.reestimate(&modal, ctx).map_err(|error| match error {
                TargetRefitError::Failed(error) => unsupported(
                    format!("the program did not run on a reference-model replicate: {error}"),
                    "a route that admits replicated outcomes",
                ),
                other @ TargetRefitError::Unsupported { .. } => other,
            })
        };
        let views: Vec<&dyn TableView> = units.iter().map(|unit| *unit as &dyn TableView).collect();
        if outcome_is_discrete(&views, self.outcome) {
            // One reference row per lag-aligned period of every unit, in unit then period order.
            let periods: Vec<(usize, usize)> = outcomes
                .iter()
                .enumerate()
                .flat_map(|(u, y)| (lags..y.len()).map(move |t| (u, t)))
                .collect();
            let observed: Vec<f64> =
                outcomes.iter().flat_map(|y| y[lags..].iter().copied()).collect();
            let reference = DiscreteReference::with_keys(&observed, |row, key| {
                let (u, t) = periods[row];
                for column in &covariates[u] {
                    key.extend((0..width).map(|k| level_key(column[t - k])));
                }
                key.extend((1..=lags).map(|j| level_key(outcomes[u][t - j])));
            });
            let (thetas, replicated) =
                self.discrete_predictive_draws(&reference, ctx, |values| {
                    let mut offset = 0;
                    let paths = outcomes
                        .iter()
                        .map(|y| {
                            let mut path = y.to_vec();
                            let periods = y.len() - lags;
                            path[lags..].copy_from_slice(&values[offset..offset + periods]);
                            offset += periods;
                            Arc::from(path)
                        })
                        .collect();
                    run(paths)
                })?;
            return posterior_predictive_target_check(&PosteriorPredictiveTarget {
                target: &self.target,
                observed: &self.original,
                draws: &thetas,
                replicated: &replicated,
                alpha: self.alpha,
            })
            .map_err(refuter_outcome);
        }
        if rows <= p + 2 {
            return Err(unsupported(
                "the reference outcome model needs more lag-aligned rows than parameters",
                "a longer series",
            ));
        }
        // Column-major design over the lag-aligned rows of every unit.
        let mut design = vec![0.0; rows * p];
        let mut response = Vec::with_capacity(rows);
        let mut row = 0;
        for (u, y) in outcomes.iter().enumerate() {
            for t in lags..y.len() {
                design[row] = 1.0;
                for (c, column) in covariates[u].iter().enumerate() {
                    for k in 0..width {
                        design[(1 + c * width + k) * rows + row] = column[t - k];
                    }
                }
                for j in 1..=lags {
                    design[(y_base + j) * rows + row] = y[t - j];
                }
                response.push(y[t]);
                row += 1;
            }
        }
        let fit = FaerBackend
            .least_squares(&design, rows, p, &response, &mut LeastSquaresWorkspace::default())
            .map_err(|error| {
                unsupported(
                    format!("the reference outcome regression could not be fit: {error}"),
                    "a full-rank reference design",
                )
            })?;
        let l = gram_cholesky_factor(
            &design,
            rows,
            p,
            "the lagged reference design is rank deficient",
        )?;
        let k = self.target.dimension();
        let draws_wanted = (self.replicates as usize).max(k + 2);
        let _lease = admit_target_cells(ctx, draws_wanted.saturating_mul(2), rows)?;
        let mut thetas = Vec::with_capacity(draws_wanted * k);
        let mut replicated = Vec::with_capacity(draws_wanted * k);
        let dof = (rows - p) as f64;
        for s in 0..draws_wanted {
            if ctx.cancellation.is_cancelled() {
                return Err(TargetRefitError::Failed(ValidationError::Cancelled));
            }
            let mut rng = target_refuter_stream(
                TargetRefuterKind::PosteriorPredictive,
                u32::try_from(s).unwrap_or(u32::MAX),
                ctx,
            );
            let chi2 = sample_gamma(dof / 2.0, 0.5, &mut rng);
            let sigma = (fit.rss / chi2.max(f64::MIN_POSITIVE)).sqrt();
            let mut w: Vec<f64> =
                (0..p).map(|_| antecedent_kernels::standard_normal(&mut rng)).collect();
            for i in (0..p).rev() {
                let mut acc = w[i];
                for q in (i + 1)..p {
                    acc -= l[q * p + i] * w[q];
                }
                w[i] = acc / l[i * p + i];
            }
            let beta: Vec<f64> =
                fit.coefficients.iter().zip(&w).map(|(b, w)| b + sigma * w).collect();
            let simulate = |noisy: bool, rng: &mut CausalRng| -> Vec<Arc<[f64]>> {
                outcomes
                    .iter()
                    .enumerate()
                    .map(|(u, y)| {
                        let mut path = y.to_vec();
                        for t in lags..y.len() {
                            let mut mean = beta[0];
                            for (c, column) in covariates[u].iter().enumerate() {
                                for k in 0..width {
                                    mean += beta[1 + c * width + k] * column[t - k];
                                }
                            }
                            for j in 1..=lags {
                                mean += beta[y_base + j] * path[t - j];
                            }
                            path[t] = if noisy {
                                mean + sigma * antecedent_kernels::standard_normal(rng)
                            } else {
                                mean
                            };
                        }
                        Arc::from(path)
                    })
                    .collect()
            };
            let mean_paths = simulate(false, &mut rng);
            let noisy_paths = simulate(true, &mut rng);
            thetas.extend(run(mean_paths)?);
            replicated.extend(run(noisy_paths)?);
        }
        posterior_predictive_target_check(&PosteriorPredictiveTarget {
            target: &self.target,
            observed: &self.original,
            draws: &thetas,
            replicated: &replicated,
            alpha: self.alpha,
        })
        .map_err(refuter_outcome)
    }
}

impl PreparedRefit<'_> {
    /// The target of every draw of the discrete reference law and of its replicate: for draw
    /// `s`, `run` recomputes the target on the outcome that gives each cell the levels of the
    /// drawn law in proportion, then on one drawn row by row from it.
    fn discrete_predictive_draws(
        &self,
        reference: &DiscreteReference,
        ctx: &ExecutionContext,
        run: impl Fn(Vec<f64>) -> Result<Vec<f64>, TargetRefitError>,
    ) -> Result<(Vec<f64>, Vec<f64>), TargetRefitError> {
        let k = self.target.dimension();
        let draws_wanted = (self.replicates as usize).max(k + 2);
        let _lease = admit_target_cells(ctx, draws_wanted.saturating_mul(2), reference.rows())?;
        let mut thetas = Vec::with_capacity(draws_wanted * k);
        let mut replicated = Vec::with_capacity(draws_wanted * k);
        for s in 0..draws_wanted {
            if ctx.cancellation.is_cancelled() {
                return Err(TargetRefitError::Failed(ValidationError::Cancelled));
            }
            let mut rng = target_refuter_stream(
                TargetRefuterKind::PosteriorPredictive,
                u32::try_from(s).unwrap_or(u32::MAX),
                ctx,
            );
            let law = reference.draw(&mut rng);
            let proportional = reference.proportional(&law);
            let drawn = reference.replicate(&law, &mut rng);
            thetas.extend(run(proportional)?);
            replicated.extend(run(drawn)?);
        }
        Ok((thetas, replicated))
    }
}

/// Whether the posterior-predictive reference model treats the outcome as discrete: declared
/// categorical or ordinal, or declared or observed binary or count
/// ([`crate::analysis::execute::discrete_outcome_kind`], the fact the route dispatch reads).
pub(in crate::analysis) fn outcome_is_discrete(
    tables: &[&dyn TableView],
    outcome: antecedent_core::VariableId,
) -> bool {
    let categorical = tables.iter().any(|table| {
        matches!(
            table.schema().get(outcome).ok().map(|variable| &variable.value_type),
            Some(antecedent_core::ValueType::Categorical | antecedent_core::ValueType::Ordinal)
        )
    });
    categorical
        || crate::analysis::execute::discrete_outcome_kind(tables.iter().copied(), outcome)
            .is_some()
}

/// The disclosure of the reference outcome model the posterior-predictive check of
/// `outcome` ran under on `data`.
pub(in crate::analysis) fn reference_model_disclosure(
    data: PreparedTargetData<'_>,
    outcome: antecedent_core::VariableId,
) -> antecedent_core::Diagnostic {
    let views: Vec<&dyn TableView> = match data {
        PreparedTargetData::Tabular(table) => vec![table as &dyn TableView],
        PreparedTargetData::Series(series) => vec![series as &dyn TableView],
        PreparedTargetData::Panel(panel) => {
            panel.units().iter().map(|unit| &unit.series as &dyn TableView).collect()
        }
        PreparedTargetData::MultiEnv(environments) => {
            environments.environments().iter().map(|series| series as &dyn TableView).collect()
        }
    };
    let discrete = outcome_is_discrete(&views, outcome);
    antecedent_core::Diagnostic::new(
        "refute.posterior_predictive.reference_model",
        antecedent_core::DiagnosticKind::Scientific,
        antecedent_core::DiagnosticSeverity::Info,
        if discrete {
            "the posterior-predictive check replicated the discrete outcome from its empirical \
             conditional law given each cell of the treatment and adjustment set (and, on a \
             series or panel, the covariates at every lag and the outcome's own observed lags), \
             the cells' posterior drawn by Dirichlet resampling; replicates take only levels \
             observed in their cell, and the target of each draw is recomputed on the outcome \
             that gives each cell the drawn levels in proportion"
        } else {
            "the posterior-predictive check replicated the continuous outcome from a \
             linear-Gaussian regression on the treatment and adjustment set (and, on a series \
             or panel, an autoregressive distributed-lag regression), the target of each draw \
             recomputed on the draw's noiseless mean"
        },
    )
    .with_fields([(
        "outcome_model",
        if discrete { "discrete_empirical" } else { "linear_gaussian" },
    )])
}

/// A float as a level: `-0.0` and `0.0` are one level.
#[allow(
    clippy::float_cmp,
    reason = "signed zeros are the one pair of equal floats with two bit patterns"
)]
fn level_key(value: f64) -> u64 {
    if value == 0.0 { 0.0_f64.to_bits() } else { value.to_bits() }
}

/// The empirical conditional law of a discrete outcome given its reference cells (distinct
/// values of the conditioning columns), over the outcome's observed levels.
struct DiscreteReference {
    /// Observed outcome levels, ascending.
    levels: Vec<f64>,
    /// Level index of every row's observed outcome.
    level_of: Vec<usize>,
    /// Rows of every cell, in row order.
    cell_rows: Vec<Vec<usize>>,
    /// Observed rows of every cell at every level, cell-major.
    counts: Vec<u64>,
}

impl DiscreteReference {
    /// The reference law of `outcome`, row `i` in the cell `keys[i]`.
    #[cfg(test)]
    fn new(outcome: &[f64], keys: impl IntoIterator<Item = Vec<u64>>) -> Self {
        let mut keys = keys.into_iter();
        Self::with_keys(outcome, |_, key| key.extend(keys.next().unwrap_or_default()))
    }

    /// The reference law of `outcome`, where `key_of(row, key)` fills `key` (empty on entry)
    /// with the values of row `row`'s conditioning columns. One buffer serves every row, and a
    /// key is stored only for each new cell, whose row counts per level are kept as the rows
    /// are grouped.
    fn with_keys(outcome: &[f64], mut key_of: impl FnMut(usize, &mut Vec<u64>)) -> Self {
        let mut levels: Vec<f64> =
            outcome.iter().map(|&value| f64::from_bits(level_key(value))).collect();
        levels.sort_by(f64::total_cmp);
        levels.dedup_by(|a, b| a.to_bits() == b.to_bits());
        let level_of: Vec<usize> = outcome
            .iter()
            .map(|&value| {
                let value = f64::from_bits(level_key(value));
                levels.binary_search_by(|level| level.total_cmp(&value)).unwrap_or(0)
            })
            .collect();
        let width = levels.len();
        let mut index: std::collections::HashMap<Vec<u64>, usize> =
            std::collections::HashMap::new();
        let mut cell_rows: Vec<Vec<usize>> = Vec::new();
        let mut counts: Vec<u64> = Vec::new();
        let mut key: Vec<u64> = Vec::new();
        for (row, &level) in level_of.iter().enumerate() {
            key.clear();
            key_of(row, &mut key);
            let cell = if let Some(&cell) = index.get(key.as_slice()) {
                cell
            } else {
                let cell = cell_rows.len();
                index.insert(key.clone(), cell);
                cell_rows.push(Vec::new());
                counts.extend(std::iter::repeat_n(0, width));
                cell
            };
            cell_rows[cell].push(row);
            counts[cell * width + level] += 1;
        }
        Self { levels, level_of, cell_rows, counts }
    }

    fn rows(&self) -> usize {
        self.level_of.len()
    }

    /// One Dirichlet draw of every cell's conditional law (cell-major, one entry per level):
    /// the Bayesian-bootstrap row weights summed by cell and level are independent
    /// `Gamma(count, 1)` masses (Dirichlet aggregation), so one gamma is drawn per observed
    /// cell and level and normalized within the cell, the law the summed row weights have.
    #[allow(clippy::cast_precision_loss, reason = "cell counts are far below 2^53")]
    fn draw(&self, rng: &mut CausalRng) -> Vec<f64> {
        let width = self.levels.len();
        let mut law: Vec<f64> = self
            .counts
            .iter()
            .map(|&count| if count == 0 { 0.0 } else { sample_gamma(count as f64, 1.0, rng) })
            .collect();
        for cell in law.chunks_mut(width) {
            let total: f64 = cell.iter().sum();
            for probability in cell {
                *probability /= total;
            }
        }
        law
    }

    /// The outcome giving every cell's rows the levels of `law` in proportion: each level
    /// gets the floor of its share of the cell's rows, the remaining rows go to the largest
    /// remainders (ties to the lower level), and levels are laid out in level order over the
    /// cell's rows in row order.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "a share of a cell's rows is a non-negative count no larger than the cell"
    )]
    fn proportional(&self, law: &[f64]) -> Vec<f64> {
        let width = self.levels.len();
        let mut out = vec![0.0; self.rows()];
        for (cell, rows) in self.cell_rows.iter().enumerate() {
            let shares = &law[cell * width..(cell + 1) * width];
            let quotas: Vec<f64> = shares.iter().map(|p| p * rows.len() as f64).collect();
            let mut counts: Vec<usize> = quotas.iter().map(|q| q.floor() as usize).collect();
            let assigned: usize = counts.iter().sum();
            let mut order: Vec<usize> = (0..width).filter(|&level| shares[level] > 0.0).collect();
            order.sort_by(|&a, &b| {
                (quotas[b] - quotas[b].floor())
                    .total_cmp(&(quotas[a] - quotas[a].floor()))
                    .then(a.cmp(&b))
            });
            for &level in order.iter().cycle().take(rows.len().saturating_sub(assigned)) {
                counts[level] += 1;
            }
            let mut next = rows.iter();
            for (level, &count) in counts.iter().enumerate() {
                for row in next.by_ref().take(count) {
                    out[*row] = self.levels[level];
                }
            }
        }
        out
    }

    /// A replicate: every row's level drawn independently from its cell's `law`. Each cell's
    /// level counts are one multinomial draw over the cell's rows (sequential binomials), and
    /// the drawn levels go to the cell's rows in uniformly random order, which is the law of
    /// independent draws row by row.
    fn replicate(&self, law: &[f64], rng: &mut CausalRng) -> Vec<f64> {
        let width = self.levels.len();
        let mut out = vec![0.0; self.rows()];
        for (cell, rows) in self.cell_rows.iter().enumerate() {
            let counts = multinomial(rows.len(), &law[cell * width..(cell + 1) * width], rng);
            let mut order = rows.clone();
            shuffle(rng, &mut order);
            let mut next = order.iter();
            for (level, &count) in counts.iter().enumerate() {
                for &row in next.by_ref().take(count) {
                    out[row] = self.levels[level];
                }
            }
        }
        out
    }
}

/// One multinomial draw of `trials` over the categories of `shares` (summing to one): a
/// binomial per category of the trials left, at its share of the mass left; a category of
/// zero share draws none.
fn multinomial(trials: usize, shares: &[f64], rng: &mut CausalRng) -> Vec<usize> {
    let mut counts = vec![0; shares.len()];
    let mut left = trials;
    let mut mass = 1.0_f64;
    let last = shares.iter().rposition(|&share| share > 0.0);
    for (category, &share) in shares.iter().enumerate() {
        if left == 0 || share <= 0.0 {
            continue;
        }
        if Some(category) == last {
            counts[category] = left;
            break;
        }
        let drawn = binomial(left, (share / mass).clamp(0.0, 1.0), rng);
        counts[category] = drawn;
        left -= drawn;
        mass -= share;
    }
    counts
}

/// One `Binomial(trials, p)` draw, exactly: the successes among the trials located by
/// geometric gaps between them, counting the rarer outcome (`p <= 1/2` by symmetry), so the
/// work is the expected count of that outcome.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "a gap is a non-negative whole number of trials, capped at the trials left"
)]
fn binomial(trials: usize, p: f64, rng: &mut CausalRng) -> usize {
    if p <= 0.0 {
        return 0;
    }
    if p >= 1.0 {
        return trials;
    }
    let (q, flipped) = if p > 0.5 { (1.0 - p, true) } else { (p, false) };
    let log_miss = (-q).ln_1p();
    let mut successes = 0;
    let mut position = 0_usize;
    loop {
        // Trials up to and including the next success: Geometric(q) on {1, 2, ...}.
        let u = rng.next_f64().max(f64::MIN_POSITIVE);
        let gap = (u.ln() / log_miss).floor();
        if gap >= (trials - position) as f64 {
            break;
        }
        position += gap as usize + 1;
        successes += 1;
        if position >= trials {
            break;
        }
    }
    if flipped { trials - successes } else { successes }
}

#[cfg(test)]
mod tests {
    use super::{DiscreteReference, binomial, level_key};
    use antecedent_core::{ExecutionContext, StreamDomain};

    #[test]
    fn discrete_replicates_take_only_levels_observed_in_their_cell() {
        // Cell 0 sees levels {0, 1}, cell 1 only {2}, cell 2 {0, 2} (`-0.0` is the level 0).
        let outcome = [0.0, 1.0, 1.0, 0.0, 2.0, 2.0, 2.0, -0.0, 2.0, 0.0];
        let cells: [u64; 10] = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2];
        let reference = DiscreteReference::new(&outcome, cells.iter().map(|&cell| vec![cell]));
        assert_eq!(reference.levels, vec![0.0, 1.0, 2.0]);
        let observed = |cell: u64| -> Vec<u64> {
            outcome
                .iter()
                .zip(cells)
                .filter(|(_, c)| *c == cell)
                .map(|(&y, _)| level_key(y))
                .collect()
        };
        let ctx = ExecutionContext::for_tests(5);
        for s in 0..64 {
            let mut rng = ctx.rng.stream_for(StreamDomain::Resample, s);
            let law = reference.draw(&mut rng);
            for shares in law.chunks(3) {
                assert!((shares.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{law:?}");
            }
            let proportional = reference.proportional(&law);
            let drawn = reference.replicate(&law, &mut rng);
            for (row, &cell) in cells.iter().enumerate() {
                for value in [proportional[row], drawn[row]] {
                    assert!(observed(cell).contains(&level_key(value)), "row {row}: {value}");
                }
            }
            // The proportional outcome gives each level its share of the cell, within one row.
            for cell in 0..3_u64 {
                let rows: Vec<usize> = (0..10).filter(|&row| cells[row] == cell).collect();
                for (level, &value) in reference.levels.iter().enumerate() {
                    let count = rows
                        .iter()
                        .filter(|&&row| level_key(proportional[row]) == level_key(value))
                        .count();
                    #[allow(clippy::cast_precision_loss, reason = "counts of ten rows")]
                    let share = law[usize::try_from(cell).unwrap() * 3 + level] * rows.len() as f64;
                    #[allow(clippy::cast_precision_loss, reason = "counts of ten rows")]
                    let gap = (count as f64 - share).abs();
                    assert!(gap < 1.0, "cell {cell} level {value}: {count} vs {share}");
                }
            }
        }
    }

    /// Mean and variance of a sample.
    #[allow(clippy::cast_precision_loss, reason = "sample sizes far below 2^53")]
    fn moments(values: &[f64]) -> (f64, f64) {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        (mean, values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0))
    }

    /// The geometric-gap binomial has the binomial mean and variance on both sides of one half.
    #[test]
    #[allow(clippy::cast_precision_loss, reason = "counts far below 2^53")]
    fn binomial_draws_have_the_binomial_moments() {
        let ctx = ExecutionContext::for_tests(9);
        for (trials, p) in [(1000_usize, 0.3), (1000, 0.8), (7, 0.5), (40, 0.02)] {
            let mut rng = ctx.rng.stream_for(StreamDomain::Resample, 1);
            let draws: Vec<f64> =
                (0..20_000).map(|_| binomial(trials, p, &mut rng) as f64).collect();
            assert!(draws.iter().all(|&d| d <= trials as f64));
            let (mean, variance) = moments(&draws);
            let n = trials as f64;
            let expected = n * p * (1.0 - p);
            assert!((mean - n * p).abs() < 5.0 * (expected / 20_000.0).sqrt(), "{trials} {p}");
            assert!((variance / expected - 1.0).abs() < 0.06, "{trials} {p}: {variance}");
        }
        let mut rng = ctx.rng.stream_for(StreamDomain::Resample, 2);
        assert_eq!(binomial(12, 0.0, &mut rng), 0);
        assert_eq!(binomial(12, 1.0, &mut rng), 12);
    }

    /// A replicate drawn as one multinomial per cell, its levels dealt to the cell's rows in
    /// random order, is the row-by-row draw in law: every cell's level counts have the
    /// multinomial mean and variance, and every row takes each level with its cell's share.
    /// The cell laws drawn as one gamma per observed cell and level have the Dirichlet moments
    /// of the cell's counts, the law of the summed row weights.
    #[test]
    #[allow(clippy::cast_precision_loss, reason = "counts far below 2^53")]
    fn cell_count_replicates_are_row_by_row_draws_in_law() {
        const DRAWS: usize = 20_000;
        // Cell 0: 20 rows over levels {0, 1, 2}; cell 1: 10 rows over {0, 1}.
        let mut outcome = Vec::new();
        let mut cells = Vec::new();
        for row in 0..20 {
            outcome.push(f64::from(row % 3));
            cells.push(0_u64);
        }
        for row in 0..10 {
            outcome.push(f64::from(row % 2));
            cells.push(1);
        }
        let reference = DiscreteReference::new(&outcome, cells.iter().map(|&cell| vec![cell]));
        let law = [0.2, 0.5, 0.3, 0.6, 0.4, 0.0];
        let ctx = ExecutionContext::for_tests(13);
        let mut rng = ctx.rng.stream_for(StreamDomain::Resample, 3);
        let mut counts: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(DRAWS));
        let mut row_three = Vec::with_capacity(DRAWS);
        let mut row_twenty_five = Vec::with_capacity(DRAWS);
        for _ in 0..DRAWS {
            let drawn = reference.replicate(&law, &mut rng);
            for cell in 0..2 {
                for (level, &value) in reference.levels.iter().enumerate() {
                    let count = drawn
                        .iter()
                        .zip(&cells)
                        .filter(|&(&y, &c)| c == cell as u64 && level_key(y) == level_key(value))
                        .count();
                    counts[cell * 3 + level].push(count as f64);
                }
            }
            row_three.push(f64::from(u8::from(level_key(drawn[3]) == level_key(1.0))));
            row_twenty_five.push(f64::from(u8::from(level_key(drawn[25]) == level_key(0.0))));
        }
        for (index, sample) in counts.iter().enumerate() {
            let n = if index < 3 { 20.0 } else { 10.0 };
            let p = law[index];
            let (mean, variance) = moments(sample);
            if p == 0.0 {
                assert!(sample.iter().all(|&c| c == 0.0), "a zero share draws no row");
                continue;
            }
            let expected = n * p * (1.0 - p);
            assert!((mean - n * p).abs() < 5.0 * (expected / DRAWS as f64).sqrt(), "{index}");
            assert!((variance / expected - 1.0).abs() < 0.06, "{index}: {variance}");
        }
        for (sample, p) in [(&row_three, 0.5), (&row_twenty_five, 0.6)] {
            let (mean, _) = moments(sample);
            assert!((mean - p).abs() < 5.0 * (p * (1.0 - p) / DRAWS as f64).sqrt(), "{mean}");
        }
        // Dirichlet moments of the cell laws: cell 0 counts (7, 7, 6), cell 1 counts (5, 5, 0).
        let mut shares: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(DRAWS));
        for _ in 0..DRAWS {
            for (index, share) in reference.draw(&mut rng).into_iter().enumerate() {
                shares[index].push(share);
            }
        }
        for (index, (count, total)) in
            [(7.0, 20.0), (7.0, 20.0), (6.0, 20.0), (5.0, 10.0), (5.0, 10.0), (0.0, 10.0)]
                .into_iter()
                .enumerate()
        {
            let (mean, variance) = moments(&shares[index]);
            let expected = count * (total - count) / (total * total * (total + 1.0));
            if count == 0.0 {
                assert!(shares[index].iter().all(|&s| s == 0.0));
                continue;
            }
            assert!(
                (mean - count / total).abs() < 5.0 * (expected / DRAWS as f64).sqrt(),
                "{index}: {mean}"
            );
            assert!((variance / expected - 1.0).abs() < 0.06, "{index}: {variance}");
        }
    }
}
