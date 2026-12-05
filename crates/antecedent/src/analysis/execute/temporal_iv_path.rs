// SPDX-License-Identifier: MIT OR Apache-2.0
//! Lagged-instrument effect of a single-step temporal query on one series.
//!
//! The instrument is a lagged variable the unfolded window graph certifies: not a descendant of
//! the treatment, connected to it, and separated from the outcome once the treatment's out-edges
//! are cut. The graph supplies exclusion and exogeneity; a time column supplies neither.
//! Relevance is checked at every fit by the first-stage F statistic of the data, with a fixed
//! threshold of 10, and a weaker first stage is refused.
//!
//! The estimate is the Wald contrast of the lag-aligned rows: instrument at `t - lag`, treatment
//! at `t`, outcome `horizon` steps after the treatment. Rows of one series are serially dependent
//! and the contrast treats them as independent, so its homoskedastic standard error and the
//! Bayesian reduced-form ratio posterior carry no serial-dependence correction; that premise is
//! recorded on the result. Neither estimator is supported and calibration is `not_measured`.
//!
//! A cheap or full validation suite runs the temporal effect refuters of the series with every
//! re-estimation through the same estimator ([`LaggedInstrumentRefit`]): the Wald contrast, or
//! the reduced-form ratio posterior mean, of the perturbed lag-aligned rows. A refit does not
//! refuse a weak first stage, since a placebo treatment is weak by construction; the original
//! fit keeps the refusal.

use antecedent_estimate::DrawSpec;
use antecedent_estimate::lagged_instrument::{
    LaggedInstrumentSample, fit_lagged_instrument, fit_lagged_instrument_posterior,
};

use super::panel_link_path::effect_draws_posterior;
use super::{
    Arc, CausalError, Diagnostic, DiagnosticKind, DiagnosticSeverity, EffectEstimate,
    EstimationWorkspace, EstimatorId, ExecutionContext, IdentifiedExecuteExtras,
    IdentifiedExecuteFinish, IdentifierId, InferenceMode, Instant, OverlapPolicy,
    PhysicalExecutionPlan, RefutationRun, RefuteSuite, Strategy, StudyResult, TableView,
    TabularData, TemporalDag, TemporalEffectQuery, TemporalRefitContext, effect_from_posterior,
    elapsed_ns, temporal_refuter_average,
};
use crate::analysis::temporal_iv_identification::identify_temporal_instrument;
use antecedent_core::VariableId;
use antecedent_data::TimeSeriesData;

/// First-stage F below which the lagged instrument is refused as weak.
const WEAK_F_THRESHOLD: f64 = 10.0;
const IV_BACKEND: &str = "gaussian.temporal_lagged_instrument_ratio";

impl super::Study {
    /// Execute the lagged-instrument estimator selected on a temporal effect.
    #[allow(
        clippy::too_many_lines,
        reason = "one estimator: certify the lag, fit the contrast or the reduced-form posterior, and record the independent-row premise"
    )]
    pub(super) fn execute_temporal_iv(
        &self,
        data: &TimeSeriesData,
        graph: &TemporalDag,
        query: &TemporalEffectQuery,
        physical: &PhysicalExecutionPlan,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        super::series_weights::refuse_unread_series_weights(
            data,
            "the temporal instrumental-variable estimate",
        )?;
        let started = Instant::now();
        let delta = treatment_delta(query)?;
        let (identification, estimand, indexer, certified_instrument, identify_cached) =
            if let Some((cache, prepared)) = self.reuse_temporal_identification(physical) {
                let entry = cache.get(query.horizon_steps).ok_or_else(|| CausalError::Compile {
                    message: "prepared temporal identification missing query horizon".into(),
                })?;
                (
                    entry.identification.clone(),
                    entry.estimand.clone(),
                    entry.indexer.clone(),
                    None,
                    prepared,
                )
            } else {
                super::report_identify_compute(ctx);
                let found = identify_temporal_instrument(graph, query, ctx)?;
                (found.identification, found.estimand, found.indexer, Some(found.instrument), false)
            };
        let instrument = if let Some(instrument) = certified_instrument {
            instrument
        } else {
            let dense =
                estimand.instruments.first().copied().ok_or_else(|| CausalError::Compile {
                    message: "temporal instrument estimand names no instrument".into(),
                })?;
            indexer.key_of(dense.raw()).map_err(CausalError::rejected)?
        };
        let treatment_at = query.try_treatment_offset().map_err(CausalError::rejected)?;
        let lag = usize::try_from(i64::from(treatment_at) - i64::from(instrument.offset)).map_err(
            |_| CausalError::Compile {
                message: "the temporal instrument does not precede the treatment".into(),
            },
        )?;
        let horizon = usize::try_from(i64::from(query.outcome_offset()?) - i64::from(treatment_at))
            .map_err(|_| CausalError::Compile {
                message: "the outcome precedes the treatment".into(),
            })?;
        let columns = (
            data.float64_values(instrument.variable).map_err(CausalError::rejected)?,
            data.float64_values(query.treatment).map_err(CausalError::rejected)?,
            data.float64_values(query.outcome).map_err(CausalError::rejected)?,
        );
        let kept = columns.0.len().saturating_sub(horizon);
        let (instrument_rows, treatment_rows, outcome_rows) = (
            columns.0.get(..kept).unwrap_or_default(),
            columns.1.get(..kept).unwrap_or_default(),
            columns.2.get(horizon..).unwrap_or_default(),
        );
        let sample = LaggedInstrumentSample {
            instrument: instrument_rows,
            treatment: treatment_rows,
            outcome: outcome_rows,
            lag,
        };
        let mut assumptions = identification.required_assumptions.clone();
        assumptions.push(dependence_assumption());
        let (estimate, posterior, estimator_id, note, n_draws) = match &self.settings.inference {
            InferenceMode::Frequentist => {
                let fit =
                    fit_lagged_instrument(&sample, WEAK_F_THRESHOLD).map_err(CausalError::from)?;
                let estimate = EffectEstimate::new(
                    fit.effect * delta,
                    fit.homoskedastic_se * delta.abs(),
                    assumptions,
                    OverlapPolicy::ExplicitOverride,
                )
                .with_n_obs(u64::try_from(fit.aligned_rows).unwrap_or(u64::MAX));
                let note = format!(
                    "{}; first-stage F {:.3}, {} aligned rows, lag {}; homoskedastic standard \\
                     error of independent rows; calibration not_measured",
                    fit.model, fit.first_stage_f, fit.aligned_rows, fit.lag
                );
                (estimate, None, EstimatorId::TemporalLaggedInstrument, note, None)
            }
            InferenceMode::Bayesian(cfg) => {
                if cfg.has_transfer() {
                    return Err(CausalError::Unsupported {
                        message: "bayesian.temporal.lagged_instrument uses independent Gaussian \\
                                  priors on the reduced-form coefficients and does not accept \\
                                  coefficient or transferred priors",
                    });
                }
                let mut fit = fit_lagged_instrument_posterior(
                    &sample,
                    cfg.prior_scale,
                    DrawSpec::new(cfg.n_draws, ctx.rng.master_seed()),
                    WEAK_F_THRESHOLD,
                )
                .map_err(CausalError::from)?;
                for draw in &mut fit.effect_draws {
                    *draw *= delta;
                }
                let posterior = effect_draws_posterior(
                    &fit.effect_draws,
                    identification.status,
                    assumptions,
                    IV_BACKEND,
                )?;
                let estimate = effect_from_posterior(&posterior)?
                    .with_n_obs(u64::try_from(fit.aligned_rows).unwrap_or(u64::MAX));
                let note = format!(
                    "{}; first-stage F {:.3}, {} aligned rows, lag {}; N(0, {}^2) prior on each \\
                     reduced-form coefficient; calibration not_measured",
                    fit.model, fit.first_stage_f, fit.aligned_rows, fit.lag, fit.prior_sd
                );
                let draws = u32::try_from(fit.effect_draws.len()).unwrap_or(u32::MAX);
                (
                    estimate,
                    Some(posterior),
                    EstimatorId::BayesianTemporalLaggedInstrument,
                    note,
                    Some(draws),
                )
            }
        };
        let mut diagnostics = vec![Diagnostic::new(
            "estimate.temporal.lagged_instrument",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Info,
            note,
        )];
        let refutations = if self.settings.refute == RefuteSuite::None {
            Vec::new()
        } else {
            let refit = LaggedInstrumentRefit {
                instrument: instrument.variable,
                treatment: query.treatment,
                outcome: query.outcome,
                lag,
                horizon,
                delta,
                bayesian: match &self.settings.inference {
                    InferenceMode::Bayesian(cfg) => Some((cfg.prior_scale, cfg.n_draws)),
                    InferenceMode::Frequentist => None,
                },
            };
            let tabular = TabularData::new(data.storage().clone());
            let average = temporal_refuter_average(query);
            let mut workspace = EstimationWorkspace::default();
            let outcomes = RefutationRun {
                data: &tabular,
                estimand: &estimand,
                query: &average,
                estimate: &estimate,
                suite: self.settings.refute,
                estimator: estimator_id.as_str(),
                custom: &self.declared.custom_validators,
                temporal: Some(TemporalRefitContext {
                    indexer: &indexer,
                    temporal_query: query,
                    split: self.declared.split.as_ref(),
                    kernel_policy: &ctx.kernel_policy,
                    time_index: Some(data.time_index()),
                    panel: None,
                    gaps: false,
                }),
            }
            .outcomes_with(Some(&refit), &mut workspace, None, ctx)?;
            diagnostics.extend(super::validator_not_applicable_diagnostics(&outcomes));
            antecedent_validate::ValidationSuite::reports_only(&outcomes)
        };
        let mut result = self.finish_identified_execute(
            IdentifiedExecuteFinish::new(
                physical,
                identification,
                estimand,
                estimate,
                Strategy::new(IdentifierId::TemporalIvUnfolded, estimator_id),
                query.treatment,
                query.outcome,
            )
            .identify_cached(identify_cached)
            .wall_time_ns(elapsed_ns(started))
            .cancelled(ctx.cancellation.is_cancelled())
            .extras(IdentifiedExecuteExtras {
                posterior,
                n_draws,
                diagnostics: Some(diagnostics),
                estimate_provenance: Some((
                    Arc::from("estimate.temporal_lagged_instrument"),
                    Arc::from("estimate.temporal.lagged_instrument"),
                )),
                ..Default::default()
            }),
        );
        result.refutations = refutations;
        Ok(result)
    }
}

/// Re-estimation of the lagged-instrument contrast on perturbed series rows, through the
/// estimator that produced the original: the Wald contrast, or the posterior mean of the
/// reduced-form ratio under the same prior and draw count.
#[derive(Clone, Copy, Debug)]
struct LaggedInstrumentRefit {
    instrument: VariableId,
    treatment: VariableId,
    outcome: VariableId,
    lag: usize,
    horizon: usize,
    delta: f64,
    /// Prior scale and draw count of the Bayesian estimator; `None` for the Wald contrast.
    bayesian: Option<(f64, usize)>,
}

type AlignedInstrumentColumns = (Vec<f64>, Vec<f64>, Vec<f64>);

impl LaggedInstrumentRefit {
    /// The lag-aligned columns of a table: instrument at `t - lag`, treatment at `t`, outcome
    /// `horizon` steps after the treatment.
    fn aligned(
        &self,
        data: &TabularData,
    ) -> Result<AlignedInstrumentColumns, antecedent_validate::ValidationError> {
        let column = |id| {
            TableView::float64_values(data, id).map_err(antecedent_validate::ValidationError::from)
        };
        let (z, t, y) = (column(self.instrument)?, column(self.treatment)?, column(self.outcome)?);
        let rows = z.len().saturating_sub(self.horizon + self.lag);
        let z = z[..rows].to_vec();
        let t = t[self.lag..self.lag + rows].to_vec();
        let y = y[self.lag + self.horizon..self.lag + self.horizon + rows].to_vec();
        Ok((z, t, y))
    }

    /// The effect of already aligned rows. The sample is shifted by one row so that the
    /// estimator's lag-one alignment pairs each instrument with its own aligned treatment and
    /// outcome.
    fn effect_of(
        &self,
        (z, t, y): (&[f64], &[f64], &[f64]),
        seed: u64,
    ) -> Result<(f64, f64, usize), antecedent_validate::ValidationError> {
        let pad = |values: &[f64], front: bool| {
            let mut out = Vec::with_capacity(values.len() + 1);
            if front {
                out.push(0.0);
            }
            out.extend_from_slice(values);
            if !front {
                out.push(0.0);
            }
            out
        };
        let (instrument, treatment, outcome) = (pad(z, false), pad(t, true), pad(y, true));
        let sample = LaggedInstrumentSample {
            instrument: &instrument,
            treatment: &treatment,
            outcome: &outcome,
            lag: 1,
        };
        let failed = |error: antecedent_estimate::EstimationError| {
            antecedent_validate::ValidationError::estimation_msg(error.to_string())
        };
        match self.bayesian {
            None => {
                let fit = fit_lagged_instrument(&sample, 0.0).map_err(failed)?;
                Ok((
                    fit.effect * self.delta,
                    fit.homoskedastic_se * self.delta.abs(),
                    fit.aligned_rows,
                ))
            }
            Some((prior_sd, draws)) => {
                let fit = fit_lagged_instrument_posterior(
                    &sample,
                    prior_sd,
                    DrawSpec::new(draws, seed),
                    0.0,
                )
                .map_err(failed)?;
                let n = fit.effect_draws.len() as f64;
                let mean = fit.effect_draws.iter().sum::<f64>() / n;
                let variance =
                    fit.effect_draws.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1.0);
                Ok((mean * self.delta, variance.sqrt() * self.delta.abs(), fit.aligned_rows))
            }
        }
    }
}

impl antecedent_validate::common::EffectRefit for LaggedInstrumentRefit {
    fn refit(
        &self,
        data: &TabularData,
        _extra_contemporaneous: &[VariableId],
        ctx: &ExecutionContext,
    ) -> Result<EffectEstimate, antecedent_validate::ValidationError> {
        // Added contemporaneous covariates do not enter a just-identified Wald contrast: the
        // instrument's exclusion and exogeneity, not an adjustment set, identify the effect.
        let (z, t, y) = self.aligned(data)?;
        let (effect, se, rows) = self.effect_of((&z, &t, &y), ctx.rng.master_seed())?;
        Ok(EffectEstimate::new(
            effect,
            se,
            antecedent_core::AssumptionSet::default(),
            OverlapPolicy::ExplicitOverride,
        )
        .with_n_obs(u64::try_from(rows).unwrap_or(u64::MAX)))
    }

    fn prepare_aligned(
        &self,
        data: &TabularData,
        ctx: &ExecutionContext,
    ) -> Option<
        Result<antecedent_validate::common::AlignedRefit, antecedent_validate::ValidationError>,
    > {
        let (z, t, y) = match self.aligned(data) {
            Ok(columns) => columns,
            Err(error) => return Some(Err(error)),
        };
        let rows = z.len();
        let refit = Self { ..*self };
        let seed = ctx.rng.master_seed();
        // A block of the cube root of the aligned rows: the series rows are serially dependent
        // and the contrast carries no dependence model of its own.
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "The rounded cube root of the row count is nonnegative and fits in usize."
        )]
        let block_length = ((rows as f64).cbrt().ceil() as usize).max(1);
        Some(Ok(antecedent_validate::common::AlignedRefit {
            rows,
            block_length,
            stand_in: None,
            estimate: Box::new(move |map: &[usize]| {
                let pick = |values: &[f64]| map.iter().map(|&i| values[i]).collect::<Vec<f64>>();
                let (zs, ts, ys) = (pick(&z), pick(&t), pick(&y));
                refit.effect_of((&zs, &ts, &ys), seed).ok().map(|(effect, _, _)| effect)
            }),
        }))
    }
}

/// The Wald fit is a per-unit slope; the query requests a finite hard-set contrast.
fn treatment_delta(query: &TemporalEffectQuery) -> Result<f64, CausalError> {
    let level = |intervention: &antecedent_core::Intervention| {
        let antecedent_core::Intervention::Set { value, .. } = intervention else {
            return None;
        };
        value.as_f64().filter(|value| value.is_finite())
    };
    let delta =
        level(&query.active).zip(level(&query.control)).map(|(active, control)| active - control);
    delta.filter(|delta| delta.is_finite()).ok_or_else(|| {
        CausalError::Estimate(antecedent_estimate::EstimationError::unsupported(
            "temporal lagged-instrument effects require finite numeric Set interventions and a finite treatment contrast",
        ))
    })
}

fn dependence_assumption() -> antecedent_core::AssumptionRecord {
    antecedent_core::AssumptionRecord {
        assumption: antecedent_core::Assumption::ParametricRestriction(
            antecedent_core::ParametricAssumption {
                id: Arc::from("temporal.lagged_instrument.independent_rows"),
                description: Arc::from(
                    "the lag-aligned rows of one series are treated as independent: the standard \\
                     error or posterior carries no serial-dependence correction",
                ),
            },
        ),
        source: antecedent_core::AssumptionSource::AlgorithmDefault {
            algorithm: Arc::from("estimate.temporal.lagged_instrument"),
        },
        scope: antecedent_core::AssumptionScope::Estimation,
        status: antecedent_core::AssumptionStatus::Declared,
    }
}
