//! Bootstrap CI coverage of the original point estimate (not placebo falsification).
//!
//! This check resamples rows, refits the same linear adjustment ATE, and asks whether
//! the *original* point estimate lies inside the percentile confidence interval of the
//! bootstrap ATEs. It is a stability / sampling-variability diagnostic — it does **not**
//! permute treatment, add noise outcomes, or otherwise falsify the causal claim the way
//! placebo / dummy-outcome refuters do.
//!
//! Report id: `bootstrap.ci_coverage`.
//!
//! Static designs use an iid row bootstrap. One-series temporal designs resample
//! circular blocks of consecutive *lag-aligned* rows of the design prepared once on
//! the original series (single-window adjustment, and composed refitters that
//! expose [`crate::common::EffectRefit::prepare_aligned`]), so every row keeps its
//! lag window, and widen the percentile interval by the circular-Bartlett fixed-b
//! factor ([`antecedent_estimate::circular_fixed_b_scale`]), matching the
//! circular-block interval the check is about. The block length is the one that
//! interval uses: the single-window adjustment's
//! [`antecedent_estimate::TemporalLinearAdjustment::dependence_block_length`]
//! ([`antecedent_estimate::dependence_block_length`] over the treatment influence
//! and every normal-equation score), and a composed refitter's
//! [`crate::common::AlignedRefit::block_length`]. A composed refitter without
//! lag-aligned evaluation is `NotApplicable`: a block bootstrap of the raw series
//! would pair outcomes with regressors from unrelated blocks. When the aligned-row
//! refit is a stand-in for the checked estimator
//! ([`crate::common::AlignedRefit::stand_in`], e.g. the least-squares contrast for
//! a Bayesian posterior mean), a failing report says so.
//!
//! On a Bayesian cell the check places the posterior mean inside a least-squares
//! bootstrap interval; it never looks at the published credible interval, so it
//! cannot detect a credible interval that is too narrow or too wide.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// RNG stream base for the aligned-row block replicates.
const BOOTSTRAP_REFUTE_STREAM: u64 = crate::streams::BOOTSTRAP_REFUTE;

use std::sync::Arc;

use antecedent_core::{ExecutionContext, TargetPopulation};
use antecedent_data::TableView;
use antecedent_estimate::{EstimationWorkspace, LinearAdjustmentAte};
use antecedent_kernels::unbiased_index;

use crate::common::{
    RefutationProblem, RefutationReport, admit_cells, complete_case_rows, forced_refit_estimator,
    full_sample_refit_ate, linear_estimator_no_bootstrap, map_drawn_problem_replicates,
    map_drawn_replicates, refit_effect_shared, with_resampled_rows,
};
use crate::error::ValidationError;

/// Row bootstrap of the whole `(T, Y, Z…)` design (iid for static designs, circular
/// blocks of lag-aligned rows with a fixed-b widening for one-series temporal designs);
/// "passes" if the original point estimate falls inside the percentile confidence
/// interval of the resampled ATEs.
///
/// Each replicate refits with `estimator.bootstrap_replicates = 0` (per the internal `fit_once` path)
/// so this never creates a nested bootstrap pool inside the resample loop.
#[derive(Clone, Debug)]
pub struct BootstrapRefute {
    /// Bootstrap replicates.
    pub replicates: u32,
    /// Confidence level for the percentile interval (e.g. 0.95).
    pub ci_level: f64,
    /// Estimator used for refits (bootstrap disabled).
    pub estimator: LinearAdjustmentAte,
}

impl Default for BootstrapRefute {
    fn default() -> Self {
        Self::new()
    }
}

/// Largest gap, in published SDs, between the published estimate and the
/// least-squares contrast for the least-squares block bootstrap to check it.
const STAND_IN_MAX_GAP_SD: f64 = 0.25;

/// Smallest fraction of the requested block replicates that must refit. A replicate that
/// fails is typically a near-singular resample, i.e. one from the tails of the sampling
/// distribution, so an interval from the survivors is not the interval the check names.
const MIN_SURVIVOR_FRACTION: f64 = 0.9;

/// Refuse when too few of `requested` block-bootstrap replicates produced an estimate.
fn require_survivors(fit: usize, requested: u32) -> Result<(), ValidationError> {
    let requested_f = f64::from(requested);
    if fit >= 2 && (fit as f64) >= MIN_SURVIVOR_FRACTION * requested_f {
        return Ok(());
    }
    Err(ValidationError::estimation_msg(format!(
        "bootstrap CI coverage: only {fit} of {requested} block replicates could be fit \
         (at least {}% and two are required; failed resamples are typically the near-singular \
         tail draws, so the survivors would give an interval that is too narrow)",
        MIN_SURVIVOR_FRACTION * 100.0
    )))
}

impl BootstrapRefute {
    fn refute_composed(
        &self,
        problem: &RefutationProblem<'_>,
        ctx: &ExecutionContext,
    ) -> Result<RefutationReport, ValidationError> {
        let temporal = problem.temporal.ok_or(ValidationError::NotApplicable {
            message: "composed bootstrap requires a temporal context",
        })?;
        if temporal.time_index.is_none() {
            return Err(ValidationError::NotApplicable {
                message: "composed bootstrap requires a series time index",
            });
        }
        // Rebuilding lags on a block-resampled raw series would pair, at every
        // block junction, an outcome with regressors from an unrelated block, so a
        // refitter without lag-aligned evaluation is not checked at all.
        let Some(aligned) =
            problem.effect_refit.and_then(|r| r.prepare_aligned_windows(problem.data, ctx))
        else {
            return Err(ValidationError::NotApplicable {
                message: "composed refitter has no lag-aligned evaluation; a block bootstrap \
                          of the raw series would misalign lags at block junctions",
            });
        };
        let (mut aligned, window_complete) = aligned?;
        let boot = match window_complete.as_deref() {
            Some(complete) => antecedent_estimate::gapped_row_block_bootstrap(
                complete,
                aligned.block_length,
                self.replicates,
                BOOTSTRAP_REFUTE_STREAM,
                ctx,
                |rows| (aligned.estimate)(rows).map(|value| vec![value]),
            ),
            None => antecedent_estimate::row_block_bootstrap_vec(
                aligned.rows,
                aligned.block_length,
                self.replicates,
                BOOTSTRAP_REFUTE_STREAM,
                ctx,
                |rows| (aligned.estimate)(rows).map(|value| vec![value]),
            ),
        };
        if boot.cancelled {
            return Err(ValidationError::Cancelled);
        }
        boot.ensure_admitted().map_err(ValidationError::from)?;
        require_survivors(boot.draws.len(), self.replicates)?;
        let scale = boot.fixed_b();
        let centre_rows: Vec<usize> = (0..aligned.rows).collect();
        let centre = (aligned.estimate)(&centre_rows).ok_or_else(|| {
            ValidationError::estimation_msg("composed bootstrap centre refit failed".to_string())
        })?;
        Ok(coverage_report(
            problem,
            boot.column(0),
            centre,
            self.ci_level,
            self.replicates,
            scale,
            aligned.stand_in.as_deref(),
        ))
    }

    /// One-series temporal adjustment: circular blocks of consecutive lag-aligned
    /// rows of the design prepared once on the original series (every row keeps
    /// its lag window), the same construction as the interval this refuter checks.
    fn refute_temporal_series(
        &self,
        problem: &RefutationProblem<'_>,
        temporal: &crate::common::TemporalRefitContext<'_>,
        time: &antecedent_data::TimeIndex,
        workspace: &mut EstimationWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<RefutationReport, ValidationError> {
        let series =
            antecedent_data::TimeSeriesData::try_new(problem.data.storage().clone(), time.clone())?;
        let estimator = antecedent_estimate::TemporalLinearAdjustment::new()
            .with_inner(forced_refit_estimator(&self.estimator));
        if temporal.gaps {
            return self
                .refute_gapped_series(problem, temporal, &series, &estimator, workspace, ctx);
        }
        let (prep, rows) = estimator
            .prepare_aligned(
                &series,
                problem.estimand,
                temporal.temporal_query,
                temporal.indexer,
                temporal.split,
                temporal.kernel_policy,
            )
            .map_err(ValidationError::from)?;
        // The published interval's blocks: sized on every normal-equation score.
        // A bootstrapped estimate carries the length its interval resampled;
        // otherwise (no replicates, or a different design) derive it once here.
        let block = match problem.original.uncertainty.block.resampling {
            Some(geometry)
                if problem.original.uncertainty.bootstrap.replicates_ok.is_some()
                    && geometry.rows == rows.rows =>
            {
                geometry.block_length
            }
            _ => estimator
                .dependence_block_length(&prep, temporal.indexer)
                .map_err(ValidationError::from)?,
        };
        // The full-sample refit and each replicate gather a design and an outcome.
        let _gather = antecedent_estimate::util::admit_gather_scratch(
            ctx,
            rows.rows,
            prep.design.ncols + 1,
            self.replicates,
        )
        .map_err(ValidationError::from)?;
        let mut x_boot = vec![0.0; rows.rows * prep.design.ncols];
        let mut y_boot = vec![0.0; rows.rows];
        // The replicates refit least squares. When the published estimate is
        // not the least-squares contrast (a Bayesian posterior mean shrunk by
        // its prior), use it as a stand-in only if the two agree to within
        // STAND_IN_MAX_GAP_SD published SDs on the full sample.
        let all_rows: Vec<usize> = (0..rows.rows).collect();
        let full = estimator
            .inner
            .ate_on_row_indices_into(&prep, workspace, &all_rows, &mut x_boot, &mut y_boot)
            .map_err(ValidationError::from)?;
        let gap = (full - problem.original.ate).abs();
        let sd = problem.original.se_analytic();
        if sd.is_finite() && sd > 0.0 && gap > STAND_IN_MAX_GAP_SD * sd {
            return Err(ValidationError::NotApplicable {
                message: "the published estimate differs from the least-squares contrast by \
                          more than 0.25 of its SD (prior shrinkage), so a least-squares \
                          block bootstrap would resample a different estimator than the one \
                          published",
            });
        }
        let stand_in = (gap > 1e-9 * full.abs().max(1.0)).then_some(
            "replicates refit the least-squares contrast as a stand-in for the published \
             estimate, which differs from it by less than 0.25 of its SD; the check places the \
             point estimate in the least-squares bootstrap interval and does not assess the \
             published interval's calibration",
        );
        let boot = antecedent_estimate::row_block_bootstrap_vec(
            rows.rows,
            block,
            self.replicates,
            BOOTSTRAP_REFUTE_STREAM,
            ctx,
            |row_src| {
                estimator
                    .inner
                    .ate_on_row_indices_into(&prep, workspace, row_src, &mut x_boot, &mut y_boot)
                    .ok()
                    .map(|ate| vec![ate])
            },
        );
        if boot.cancelled {
            return Err(ValidationError::Cancelled);
        }
        boot.ensure_admitted().map_err(ValidationError::from)?;
        require_survivors(boot.draws.len(), self.replicates)?;
        let scale = boot.fixed_b();
        Ok(coverage_report(
            problem,
            boot.column(0),
            full,
            self.ci_level,
            self.replicates,
            scale,
            stand_in,
        ))
    }

    /// One-series temporal adjustment on a series with gaps: circular blocks on the original
    /// window axis (a block never joins windows across a gap), each replicate refitting the
    /// intact windows its blocks cover. The block length is the structural rule on the window
    /// axis, and no kernel-bias widening is applied (it is defined for consecutive scores).
    fn refute_gapped_series(
        &self,
        problem: &RefutationProblem<'_>,
        temporal: &crate::common::TemporalRefitContext<'_>,
        series: &antecedent_data::TimeSeriesData,
        estimator: &antecedent_estimate::TemporalLinearAdjustment,
        workspace: &mut EstimationWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<RefutationReport, ValidationError> {
        let inputs = antecedent_estimate::TemporalDesignInputs {
            data: series,
            estimand: problem.estimand,
            query: temporal.temporal_query,
            indexer: temporal.indexer,
            split: temporal.split,
            policy: temporal.kernel_policy,
        };
        let (prep, selection) =
            estimator.prepare_with_gaps_extras(&inputs, &[]).map_err(ValidationError::from)?;
        let rows = prep.design.nrows;
        let p = prep.design.ncols;
        let span =
            (temporal.indexer.history() as usize + temporal.indexer.horizon() as usize).max(1);
        let block = antecedent_data::circular_block_length(span, selection.complete.len());
        // The full-sample refit and each replicate gather a design and an outcome; a replicate
        // keeps at most every window.
        let _gather = antecedent_estimate::util::admit_gather_scratch(
            ctx,
            selection.complete.len().max(rows),
            p + 1,
            self.replicates,
        )
        .map_err(ValidationError::from)?;
        let all_rows: Vec<usize> = (0..rows).collect();
        let mut x_full = vec![0.0; rows * p];
        let mut y_full = vec![0.0; rows];
        let full = estimator
            .inner
            .ate_on_row_indices_into(&prep, workspace, &all_rows, &mut x_full, &mut y_full)
            .map_err(ValidationError::from)?;
        let boot = antecedent_estimate::gapped_row_block_bootstrap(
            &selection.complete,
            block,
            self.replicates,
            BOOTSTRAP_REFUTE_STREAM,
            ctx,
            |row_src| {
                if row_src.len() <= p {
                    return None;
                }
                let mut x_boot = vec![0.0; row_src.len() * p];
                let mut y_boot = vec![0.0; row_src.len()];
                estimator
                    .inner
                    .ate_on_row_indices_into(&prep, workspace, row_src, &mut x_boot, &mut y_boot)
                    .ok()
                    .map(|ate| vec![ate])
            },
        );
        if boot.cancelled {
            return Err(ValidationError::Cancelled);
        }
        boot.ensure_admitted().map_err(ValidationError::from)?;
        require_survivors(boot.draws.len(), self.replicates)?;
        let scale = boot.fixed_b();
        Ok(coverage_report(
            problem,
            boot.column(0),
            full,
            self.ci_level,
            self.replicates,
            scale,
            None,
        ))
    }

    /// Defaults: 200 replicates, 95% CI.
    #[must_use]
    pub fn new() -> Self {
        Self { replicates: 200, ci_level: 0.95, estimator: linear_estimator_no_bootstrap() }
    }

    /// Run the bootstrap CI-coverage check.
    ///
    /// # Errors
    ///
    /// Data or estimation failures.
    #[allow(
        clippy::too_many_lines,
        reason = "resample, refit and compare in one pass; the stages share the replicate buffers"
    )]
    pub fn refute(
        &self,
        problem: &RefutationProblem<'_>,
        workspace: &mut EstimationWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<RefutationReport, ValidationError> {
        if self.replicates < 2 {
            return Err(ValidationError::NotApplicable {
                message: "bootstrap CI coverage requires replicates >= 2",
            });
        }
        if !(self.ci_level > 0.0 && self.ci_level < 1.0) {
            return Err(ValidationError::NotApplicable {
                message: "bootstrap CI coverage requires ci_level in (0, 1)",
            });
        }
        let n = problem.data.row_count();
        // Temporal unfolded adjustment ids are dense node ids, not schema columns.
        // Modifiers are columns either way: a missing modifier is not an estimation row.
        let mut resample_ids = problem.estimation_ids(problem.temporal.is_none());
        if problem.temporal.is_some() {
            for v in problem.data.schema().variables() {
                let id = v.id;
                if !resample_ids.contains(&id) {
                    resample_ids.push(id);
                }
            }
        }
        if problem.effect_refit.is_some() && problem.temporal.is_some() {
            return self.refute_composed(problem, ctx);
        }
        if let Some(temporal) = problem.temporal.filter(|t| t.panel.is_none())
            && let Some(time) = temporal.time_index
        {
            return self.refute_temporal_series(problem, &temporal, time, workspace, ctx);
        }
        if let Some(refit) = problem.effect_refit
            && (!refit.static_bootstrap_uses_witness_columns()
                || !matches!(problem.query.target_population, TargetPopulation::AllObserved))
        {
            return Err(ValidationError::NotApplicable {
                message: "static refitter does not declare an all-observed witness-column bootstrap",
            });
        }
        // A static custom refitter rebuilds a whole table for each serial draw.
        // Fund its row maps, validity masks and gathered columns before creating them.
        let _static_refit_scratch = if problem.temporal.is_none() && problem.effect_refit.is_some()
        {
            let width =
                resample_ids.len().checked_mul(4).and_then(|v| v.checked_add(8)).ok_or_else(
                    || ValidationError::Resource {
                        message: "bootstrap scratch size overflow".into(),
                    },
                )?;
            admit_cells(Some(ctx), n, width)?
        } else {
            None
        };
        // Resample only complete-case rows so slots that are invalid in the source (whose
        // stored values are sentinels) never enter a replicate as real observations.
        let (keep, valid) = complete_case_rows(problem.data, &resample_ids)?;
        if valid.len() < 2 {
            return Err(ValidationError::NotApplicable {
                message: "bootstrap CI coverage requires at least 2 complete-case rows",
            });
        }
        let mut rng = ctx.rng.stream(BOOTSTRAP_REFUTE_STREAM);
        let mut row_idx = vec![0usize; n];
        // AllObserved static OLS: resampling the prepared design rows is the same
        // complete-case bootstrap as rebuilding a table and calling `prepare` again.
        // ATT/ATC re-filter treatment labels after the table rebuild, and temporal
        // designs need the lag indexer, so those stay on the table path.
        let use_design = problem.temporal.is_none()
            && problem.effect_refit.is_none()
            && matches!(problem.query.target_population, TargetPopulation::AllObserved);
        if use_design {
            let estimator = forced_refit_estimator(&self.estimator);
            let prepared = estimator
                .prepare(problem.data, problem.estimand, problem.query)
                .map_err(ValidationError::from)?;
            let selected = prepared.design.row_selection.as_ref();
            if selected.len() == prepared.design.nrows {
                let mut orig_to_design = vec![usize::MAX; n];
                for (k, &orig) in selected.iter().enumerate() {
                    if orig < n {
                        orig_to_design[orig] = k;
                    }
                }
                let n_design = prepared.design.nrows;
                let ncols = prepared.design.ncols;
                let ates = map_drawn_replicates(
                    ctx,
                    self.replicates,
                    |_| {
                        for slot in &mut row_idx {
                            *slot = valid[unbiased_index(&mut rng, valid.len())];
                        }
                        let mut design_idx = vec![0usize; n_design];
                        for (k, &orig) in selected.iter().enumerate() {
                            if orig >= n {
                                return Err(ValidationError::estimation_msg(
                                    "prepared design row_selection is out of range",
                                ));
                            }
                            let src_d = orig_to_design[row_idx[orig]];
                            if src_d == usize::MAX {
                                return Err(ValidationError::estimation_msg(
                                    "bootstrap resample left the prepared design",
                                ));
                            }
                            design_idx[k] = src_d;
                        }
                        Ok(design_idx)
                    },
                    || {
                        (
                            EstimationWorkspace::default(),
                            vec![0.0; n_design * ncols],
                            vec![0.0; n_design],
                        )
                    },
                    |(workspace, x_boot, y_boot), _ctx, _r, design_idx| {
                        Ok(estimator.ate_on_row_indices_into(
                            &prepared, workspace, design_idx, x_boot, y_boot,
                        )?)
                    },
                )?;
                let centre = full_sample_refit_ate(problem, &self.estimator, workspace, ctx)?;
                return Ok(coverage_report(
                    problem,
                    ates,
                    centre,
                    self.ci_level,
                    self.replicates,
                    1.0,
                    None,
                ));
            }
        }
        let ates = map_drawn_problem_replicates(
            ctx,
            problem,
            self.replicates,
            |_| {
                for slot in &mut row_idx {
                    *slot = valid[unbiased_index(&mut rng, valid.len())];
                }
                Ok(row_idx.clone())
            },
            EstimationWorkspace::default,
            |problem, refit, workspace, ctx, _r, row_idx| {
                let data = with_resampled_rows(problem.data, &resample_ids, row_idx, &keep)?;
                let est = refit_effect_shared(
                    problem,
                    refit,
                    &data,
                    problem.estimand,
                    &[],
                    &self.estimator,
                    workspace,
                    ctx,
                )?;
                Ok(est.ate)
            },
        )?;
        // Panel temporal designs resample stacked rows iid here (no per-unit block
        // or cluster plan yet); static designs are iid by construction.
        let centre = full_sample_refit_ate(problem, &self.estimator, workspace, ctx)?;
        Ok(coverage_report(problem, ates, centre, self.ci_level, self.replicates, 1.0, None))
    }
}

/// Percentile interval of the replicate ATEs, each endpoint's distance from the
/// replicate mean multiplied by `scale` (the fixed-b factor of a circular-block
/// bootstrap, so the checked interval matches the published one; `1.0` for iid).
/// `stand_in` describes a replicate estimator that stands in for the checked one
/// and is appended to a failure condition.
fn coverage_report(
    problem: &RefutationProblem<'_>,
    mut ates: Vec<f64>,
    centre: f64,
    ci_level: f64,
    replicates: u32,
    scale: f64,
    stand_in: Option<&str>,
) -> RefutationReport {
    ates.sort_by(f64::total_cmp);
    let m = ates.len();
    let lo_frac = (1.0 - ci_level) / 2.0;
    let hi_frac = 1.0 - lo_frac;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the rounded position is scaled from a fraction in [0, 1] (a confidence level in (0, 1)) by m - 1, so it is non-negative and at most m - 1"
    )]
    let lo_idx = ((lo_frac * (m - 1) as f64).round() as usize).min(m - 1);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the rounded position is scaled from a fraction in [0, 1] (a confidence level in (0, 1)) by m - 1, so it is non-negative and at most m - 1"
    )]
    let hi_idx = ((hi_frac * (m - 1) as f64).round() as usize).min(m - 1);
    let mean_ate = ates.iter().sum::<f64>() / m as f64;
    let lo = mean_ate - scale * (mean_ate - ates[lo_idx]);
    let hi = mean_ate + scale * (ates[hi_idx] - mean_ate);
    let width = hi - lo;
    // A non-finite replicate (total order puts `-NaN` first, `NaN` last) makes the endpoints
    // or the mean non-finite; every comparison below is then false, so the check fails closed.
    let passed = centre.is_finite() && centre >= lo && centre <= hi;
    RefutationReport::builder("bootstrap.ci_coverage")
        .original_ate(problem.original.ate)
        .refuted_ate(mean_ate)
        .comparison(width)
        .informative(true)
        .passed(passed)
        .failure_condition(if passed {
            None
        } else {
            Some(Arc::from(format!(
                "full-sample refit {centre} outside {}% bootstrap CI [{lo}, {hi}] from {m} of \
                 {replicates} replicates (the refit against its own bootstrap interval: \
                 neither a placebo falsification nor a calibration check of a published \
                 credible interval){}",
                ci_level * 100.0,
                stand_in.map(|note| format!("; {note}")).unwrap_or_default()
            )))
        })
        // Replicates that produced the interval, not the number requested.
        .replicates(u32::try_from(m).unwrap_or(u32::MAX))
        .build()
}

    #[test]
    fn survivor_floor_is_ninety_percent_of_the_requested_replicates() {
        assert!(require_survivors(180, 200).is_ok());
        assert!(require_survivors(200, 200).is_ok());
        let err = require_survivors(179, 200).unwrap_err().to_string();
        assert!(err.contains("179 of 200"), "{err}");
        // Seven survivors of two hundred are refused, never reported as a 200-replicate interval.
        assert!(require_survivors(7, 200).is_err());
    }

    #[test]
    fn survivor_floor_never_admits_fewer_than_two_replicates() {
        assert!(require_survivors(1, 1).is_err());
        assert!(require_survivors(0, 2).is_err());
        assert!(require_survivors(2, 2).is_ok());
    }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn survivor_floor_is_ninety_percent_of_the_requested_replicates_and_at_least_two() {
        // (survivors, requested, admitted)
        for (survivors, requested, admitted) in [
            (180, 200, true),
            (200, 200, true),
            (179, 200, false),
            // Seven survivors of two hundred are refused, never reported as a 200-replicate interval.
            (7, 200, false),
            // Never fewer than two replicates.
            (1, 1, false),
            (0, 2, false),
            (2, 2, true),
        ] {
            assert_eq!(
                require_survivors(survivors, requested).is_ok(),
                admitted,
                "{survivors} of {requested}"
            );
        }
        let err = require_survivors(179, 200).unwrap_err().to_string();
        assert!(err.contains("179 of 200"), "{err}");
    }
}
