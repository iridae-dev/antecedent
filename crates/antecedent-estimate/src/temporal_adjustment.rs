//! Temporal linear adjustment estimator.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(
    test,
    allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "test fixtures compare exact constants and index with small literals"
    )
)]

use std::sync::Arc;

use antecedent_core::{
    AssumptionSet, ExecutionContext, HistoryWindow, InitialLaw, KernelPolicy, Lag,
    TargetPopulation, TemporalEffectQuery, VariableId,
};
use antecedent_data::{
    DiscoveryEstimationSplit, LaggedColumn, SamplingRegularity, TableView, TemporalIndexer,
    TimeIndex, TimeSeriesData,
};
use antecedent_expr::IdentifiedEstimand;
use antecedent_model::history_operators::{
    ActionTiming, CensoringAssignmentWeight, HistoryConstruction, HistoryOperatorError,
    HistoryScan, Horizon, SequentialRegression,
};
use antecedent_stats::{CompiledDesign, DesignColumnMap, DesignColumnRole, StandardizationRecord};

use crate::adjustment::{
    EffectEstimate, EstimationWorkspace, LinearAdjustmentAte, PreparedEstimationProblem,
    intervention_f64,
};
use crate::error::{EstimationError, HistoryOperatorFault};
use crate::overlap::OverlapPolicy;
use crate::se::AnalyticSeKind;

/// RNG stream base for the one-series circular-block row bootstrap.
const TEMPORAL_BLOCK_STREAM: u64 = 0x7B10_C000_0000;

/// How [`TemporalLinearAdjustment::fit_dependence_honest`] computed its SE.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalDependenceSe {
    /// Circular-block length in lag-aligned rows:
    /// [`crate::temporal_block::dependence_block_length`] of the unfolded window
    /// over the treatment influence and every normal-equation score — at least
    /// `max(history + horizon, ⌈n^{1/3}⌉)`, lengthened for a persistently
    /// dependent score. When no replicates were requested
    /// ([`Self::replicates_attempted`] is 0) the scores are not scanned and this
    /// is the plain rule length.
    pub block_length: usize,
    /// Lag-aligned rows in the fitted (and resampled) design.
    pub rows: usize,
    /// Effective rows of the treatment-coefficient score at [`Self::block_length`]
    /// ([`crate::temporal_block::score_effective_rows`]).
    pub effective_rows: f64,
    /// Bootstrap replicates evaluated (0 when none were requested).
    pub replicates_attempted: u32,
    /// Bartlett kernel-bias factor of the treatment-coefficient score at
    /// [`Self::block_length`] ([`crate::temporal_block::kernel_bias_scale`]),
    /// applied to `se_bootstrap` together with the fixed-b factor.
    pub kernel_bias: f64,
}

/// [`crate::temporal_block::dependence_block_length`] of one series' prepared
/// design: the unfolded window (`history + horizon` slices), the treatment
/// influence and every normal-equation score of the regression (the intercept's
/// score is the residual series).
/// The lag windows that carry weight: all of them without sampling weights, else the windows of
/// positive weight (a zero-weight window stays in the design to keep consecutive times but
/// contributes no score).
fn analysed_windows(prep: &PreparedEstimationProblem) -> usize {
    prep.sampling_weights
        .map_or(prep.design.nrows, |record| usize::try_from(record.rows_used).unwrap_or(usize::MAX))
        .min(prep.design.nrows)
}

fn single_window_block_length(
    prep: &PreparedEstimationProblem,
    indexer: &TemporalIndexer,
    influence: Option<&[f64]>,
) -> Result<usize, EstimationError> {
    let rows = prep.design.nrows;
    let structural_span = (indexer.history() as usize + indexer.horizon() as usize).max(1);
    // The same regression was just fitted for the point estimate, so a refusal here means
    // the block length cannot be sized on the intercept's residual score; falling back to
    // the rule length would understate the dependence without saying so.
    let normal_scores = crate::temporal_block::normal_equation_scores(
        &prep.design.matrix,
        rows,
        prep.design.ncols,
        &prep.design.outcome,
    )
    .ok_or_else(|| {
        EstimationError::stats_msg(
            "normal-equation scores of the temporal adjustment regression are unavailable, \
             so the dependence-aware block length cannot be sized",
        )
    })?;
    let scores: Vec<&[f64]> =
        influence.into_iter().chain(normal_scores.iter().map(Vec::as_slice)).collect();
    // Windows of weight zero contribute no score: the block length is sized on the windows
    // that carry the effect, not on the padded series.
    let counted = analysed_windows(prep);
    Ok(crate::temporal_block::dependence_block_length(structural_span, counted, &scores))
}

/// What a lag-aligned temporal adjustment design is prepared from.
#[derive(Clone, Copy)]
pub struct TemporalDesignInputs<'a> {
    /// The observed series.
    pub data: &'a TimeSeriesData,
    /// Unfolded backdoor identification.
    pub estimand: &'a IdentifiedEstimand,
    /// The temporal effect query.
    pub query: &'a TemporalEffectQuery,
    /// Dense-node to (variable, offset) indexer of the unfolded graph.
    pub indexer: &'a TemporalIndexer,
    /// Discovery/estimation split, when the series was split.
    pub split: Option<&'a DiscoveryEstimationSplit>,
    /// Kernel policy for the lagged-sample preparation.
    pub policy: &'a KernelPolicy,
}

/// Which lag-aligned windows of a series with gaps are intact.
///
/// Window `r` is the one ending at series time `first_time + r`; time keeps its original
/// grid, so a missing time point removes the windows that read it and moves no other row.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GapSelection {
    /// Series time of window 0.
    pub first_time: usize,
    /// Whether each window has every planned column observed.
    pub complete: Vec<bool>,
}

impl GapSelection {
    /// Segment id of every intact window, in time order: windows adjacent on the original axis
    /// share a segment and a gap starts a new one.
    #[must_use]
    pub fn segments(&self) -> Arc<[u32]> {
        crate::serial_dependence::window_segments(&self.complete)
    }

    /// Series times of the windows that were dropped, ascending.
    #[must_use]
    pub fn dropped_times(&self) -> Vec<usize> {
        self.complete
            .iter()
            .enumerate()
            .filter(|(_, intact)| !**intact)
            .map(|(r, _)| self.first_time + r)
            .collect()
    }
}

/// Apply the series' sampling weights to a lag-aligned design: window `r` is weighted by the
/// weight of the observation it ends at, series time `first_time + r`.
///
/// The weights are the weight operator's: [`CensoringAssignmentWeight::window_weights`]
/// admits them on the query's frame and normalizes them to mean one over the windows of
/// positive weight. A window of weight zero stays in the design, scaled to nothing, so the
/// windows keep their consecutive times (the block bootstrap and the HAC lags need them) and
/// contribute no score. A series with gaps, whose windows are not consecutive, refuses.
///
/// # Errors
///
/// `route_unsupported` for a gapped series; `invalid` for weights that do not cover the windows
/// or leave none with a positive weight.
fn weight_windows(
    design: CompiledDesign,
    data: &TimeSeriesData,
    query: &TemporalEffectQuery,
    first_time: usize,
    windows: usize,
    allow_gaps: bool,
) -> Result<(CompiledDesign, Option<crate::sampling_weights::SamplingWeightRecord>), EstimationError>
{
    let Some(weights) = data.storage().weights() else {
        return Ok((design, None));
    };
    if allow_gaps {
        return Err(crate::sampling_weights::unsupported_route(
            "sampling weights are read by consecutive lag windows; a series with gaps has none",
        ));
    }
    let Some(window_weights) = weights.get(first_time..first_time + windows) else {
        return Err(crate::sampling_weights::invalid(
            "the series' sampling weights do not cover its lag-aligned windows",
        ));
    };
    let cadence = data.time_index();
    let operator = CensoringAssignmentWeight::try_new(
        cadence.clone(),
        query_horizon_end(cadence, query.horizon_steps)?,
        InitialLaw::contemporaneous_observed(),
        1.0,
        1.0,
    )
    .map_err(|error| history_operator_refusal(&error))?;
    let windowed = operator
        .window_weights(window_weights)
        .map_err(|error| crate::sampling_weights::invalid(&error.to_string()))?;
    let record = crate::sampling_weights::SamplingWeightRecord {
        rows_used: windowed.rows_used as u64,
        zero_weight_rows: windowed.zero_weight_windows as u64,
        effective_sample_size: windowed.effective_sample_size,
        weight_sum: windowed.weight_sum,
    };
    Ok((crate::sampling_weights::root_weight_design(design, &windowed.weights), Some(record)))
}

/// Temporal linear adjustment for unfolded backdoor estimands.
#[derive(Clone, Debug)]
pub struct TemporalLinearAdjustment {
    /// Shared OLS / bootstrap machinery.
    pub inner: LinearAdjustmentAte,
}

impl Default for TemporalLinearAdjustment {
    fn default() -> Self {
        Self::new()
    }
}

impl TemporalLinearAdjustment {
    /// Defaults match [`LinearAdjustmentAte::new`].
    #[must_use]
    pub fn new() -> Self {
        Self { inner: LinearAdjustmentAte::new() }
    }

    /// Set the shared OLS / bootstrap machinery.
    #[must_use]
    pub fn with_inner(mut self, inner: LinearAdjustmentAte) -> Self {
        self.inner = inner;
        self
    }

    /// Prepare a lag-aligned design from series + unfolded identification.
    ///
    /// Adjustment `VariableId`s are interpreted as **dense unfolded node ids**
    /// (as returned by [`antecedent_identify::TemporalBackdoorIdentifier`]).
    ///
    /// `extra_contemporaneous` are schema (lag-0) covariates appended to the design
    /// after unfolded adjustment — used by temporal RCC refuters.
    ///
    /// # Errors
    ///
    /// Incompatible estimand, missing columns, or sample preparation failures.
    pub fn prepare(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &TemporalEffectQuery,
        indexer: &TemporalIndexer,
        split: Option<&DiscoveryEstimationSplit>,
        policy: &antecedent_core::KernelPolicy,
    ) -> Result<PreparedEstimationProblem, EstimationError> {
        self.prepare_with_extras(
            &TemporalDesignInputs { data, estimand, query, indexer, split, policy },
            &[],
        )
    }

    /// Like [`Self::prepare`], with optional lag-0 schema covariates.
    ///
    /// # Errors
    ///
    /// Incompatible estimand, missing columns, or sample preparation failures.
    pub fn prepare_with_extras(
        &self,
        inputs: &TemporalDesignInputs<'_>,
        extra_contemporaneous: &[VariableId],
    ) -> Result<PreparedEstimationProblem, EstimationError> {
        self.prepare_aligned_with_extras(inputs, extra_contemporaneous).map(|(prep, _)| prep)
    }

    /// Like [`Self::prepare`], also returning which series times the design rows
    /// read: design row `r` is the lag window ending at series time
    /// `rows.first_time + r`. Multi-design bootstraps use this to refit every
    /// design on the same resampled times
    /// ([`crate::temporal_block::aligned_block_bootstrap`]).
    ///
    /// # Errors
    ///
    /// As [`Self::prepare`].
    pub fn prepare_aligned(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &TemporalEffectQuery,
        indexer: &TemporalIndexer,
        split: Option<&DiscoveryEstimationSplit>,
        policy: &antecedent_core::KernelPolicy,
    ) -> Result<(PreparedEstimationProblem, crate::temporal_block::AlignedRows), EstimationError>
    {
        self.prepare_aligned_with_extras(
            &TemporalDesignInputs { data, estimand, query, indexer, split, policy },
            &[],
        )
    }

    fn prepare_aligned_with_extras(
        &self,
        inputs: &TemporalDesignInputs<'_>,
        extra_contemporaneous: &[VariableId],
    ) -> Result<(PreparedEstimationProblem, crate::temporal_block::AlignedRows), EstimationError>
    {
        self.prepare_windows(inputs, extra_contemporaneous, false)
            .map(|(prep, aligned, _)| (prep, aligned))
    }

    /// Like [`Self::prepare`], on a series that may have missing time points.
    ///
    /// Windows that read a missing value are dropped and every other window keeps its own
    /// time and its own lags, so nothing is concatenated across a gap. The design holds the
    /// intact windows in time order. Valid for the point estimate under outcome and
    /// covariate missingness that is independent of the innovation given the retained
    /// lagged regressors; resampling consecutive windows (the block bootstrap) is not
    /// defined across gaps, so a caller must not bootstrap the returned design.
    ///
    /// # Errors
    ///
    /// As [`Self::prepare`], and a split series (its row ranges index complete windows).
    pub fn prepare_with_gaps(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &TemporalEffectQuery,
        indexer: &TemporalIndexer,
        policy: &antecedent_core::KernelPolicy,
    ) -> Result<(PreparedEstimationProblem, GapSelection), EstimationError> {
        let (prep, _, selection) = self.prepare_windows(
            &TemporalDesignInputs { data, estimand, query, indexer, split: None, policy },
            &[],
            true,
        )?;
        let selection = selection.ok_or(EstimationError::Unsupported {
            message: "gap-aware preparation did not report its windows",
        })?;
        Ok((prep, selection))
    }

    /// [`Self::prepare_with_gaps`] with lag-0 schema covariates, for refits of a perturbed
    /// series that keeps its gaps (the refuters).
    ///
    /// # Errors
    ///
    /// As [`Self::prepare_with_gaps`].
    pub fn prepare_with_gaps_extras(
        &self,
        inputs: &TemporalDesignInputs<'_>,
        extra_contemporaneous: &[VariableId],
    ) -> Result<(PreparedEstimationProblem, GapSelection), EstimationError> {
        let inputs = TemporalDesignInputs { split: None, ..*inputs };
        let (prep, _, selection) = self.prepare_windows(&inputs, extra_contemporaneous, true)?;
        let selection = selection.ok_or(EstimationError::Unsupported {
            message: "gap-aware preparation did not report its windows",
        })?;
        Ok((prep, selection))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "resolve lag-aligned columns, prepare the sample, then split and gather the design inputs; every step reads the same aligned row range"
    )]
    fn prepare_windows(
        &self,
        inputs: &TemporalDesignInputs<'_>,
        extra_contemporaneous: &[VariableId],
        allow_gaps: bool,
    ) -> Result<
        (PreparedEstimationProblem, crate::temporal_block::AlignedRows, Option<GapSelection>),
        EstimationError,
    > {
        let TemporalDesignInputs { data, estimand, query, indexer, split, .. } = *inputs;
        if self.inner.overlap != OverlapPolicy::ExplicitOverride {
            return Err(EstimationError::Overlap {
                message: "temporal linear adjustment requires ExplicitOverride overlap policy",
            });
        }
        // A window adjustment set from the generalized adjustment criterion (a latent-confounded
        // template whose adjustment set blocks the open paths) is read exactly as a backdoor set.
        if !matches!(
            estimand.method_kind().ok(),
            Some(
                antecedent_expr::EstimandMethod::TemporalBackdoorUnfolded
                    | antecedent_expr::EstimandMethod::BackdoorAdjustment
            )
        ) && !estimand.is_adjustment_shaped()
        {
            return Err(EstimationError::IncompatibleEstimand {
                message: "TemporalLinearAdjustment expects temporal.backdoor.unfolded",
            });
        }
        query.validate()?;

        let modifiers = checked_effect_modifiers(query, data)?;
        refuse_multi_step_schedule(&query.policy)?;
        if query.target_population != TargetPopulation::AllObserved {
            return Err(EstimationError::TargetPopulation);
        }
        // Lagged samples are anchored at the latest queried outcome. Temporal
        // query offsets are absolute around the policy origin, so horizons > 1
        // otherwise appear as unsupported positive ("future") lags even though
        // the same design is representable by shifting every column together.
        // The anchor is the history operator's admitted horizon, not the query's
        // step count.
        let sample_anchor = outcome_sample_anchor(data.time_index(), query)?.max(0);
        let t_lag =
            offset_to_lag(query.try_treatment_offset()?.checked_sub(sample_anchor).ok_or_else(
                || EstimationError::unsupported("treatment offset exceeds the temporal lag range"),
            )?)?;
        let y_lag = offset_to_lag(query.outcome_offset()?.checked_sub(sample_anchor).ok_or_else(
            || EstimationError::unsupported("outcome offset exceeds the temporal lag range"),
        )?)?;

        let mut cols =
            Vec::with_capacity(2 + estimand.adjustment_set.len() + extra_contemporaneous.len());
        cols.push(LaggedColumn { variable: query.treatment, lag: t_lag });
        cols.push(LaggedColumn { variable: query.outcome, lag: y_lag });

        let mut adj_keys = Vec::new();
        // A declared modifier is read at the outcome's lag, ahead of the adjustment nodes; an
        // adjustment node that is the modifier itself is the same column and is read once.
        for &modifier in modifiers {
            cols.push(LaggedColumn { variable: modifier, lag: y_lag });
            adj_keys.push(modifier);
        }
        for &dense_var in estimand.adjustment_set.iter() {
            let key = indexer.key_of(dense_var.raw())?;
            let lag = offset_to_lag(key.offset - sample_anchor).map_err(|_| {
                EstimationError::unsupported(
                    "adjustment node sits after this horizon's sample anchor and \
                     cannot be lag-aligned",
                )
            })?;
            if modifiers.contains(&key.variable) && lag == y_lag {
                continue;
            }
            cols.push(LaggedColumn { variable: key.variable, lag });
            adj_keys.push(key.variable);
        }
        let lag0 = Lag::from_raw(0);
        for &vid in extra_contemporaneous {
            cols.push(LaggedColumn { variable: vid, lag: lag0 });
            adj_keys.push(vid);
        }

        let max_lag = cols.iter().map(|c| c.lag.raw()).max().unwrap_or(0);
        let scan = HistoryScan::plan(data, max_lag, Arc::<[LaggedColumn]>::from(cols))?;
        let sample = scan.borrow_columns(data, allow_gaps)?;
        let complete = sample.complete;

        let split = match split {
            Some(split) => {
                split.ensure_series_len(data.row_count()).map_err(EstimationError::from)?;
                Some(
                    split
                        .bind_embargo(
                            antecedent_core::DeclaredSamplingDesign::DependentTimeSeries,
                            max_lag,
                        )
                        .map_err(EstimationError::from)?,
                )
            }
            None => None,
        };
        let split = split.as_ref();
        let n = scan.lag_plan().n_effective();
        let (row_start, row_end) = if let Some(s) = split {
            // Prepared row `r` is the lag window `[r, r + max_lag]`. A row belongs to the
            // estimation half only when its whole window does: `r >= estimation.start` (so
            // no lagged regressor reads a discovery-half observation) and
            // `r + max_lag < estimation.end`.
            let est_start = s.estimation.start;
            let est_end = s.estimation.end.saturating_sub(max_lag as usize).min(n);
            if est_start >= est_end {
                return Err(EstimationError::data_msg(
                    "estimation split empty after lag alignment",
                ));
            }
            (est_start, est_end)
        } else {
            (0, n)
        };
        let nrows = row_end - row_start;
        // Intact windows only, in time order; every window when the series has no gaps.
        let selected: Vec<usize> = match &complete {
            Some(intact) => (0..nrows).filter(|&r| intact[row_start + r]).collect(),
            None => (0..nrows).collect(),
        };
        if allow_gaps && selected.len() < 3 {
            return Err(EstimationError::data_msg(
                "fewer than three complete lag windows remain after dropping windows that read a missing value",
            ));
        }
        let design = selected_window_design(
            &sample.columns,
            &adj_keys,
            modifiers.len(),
            &selected,
            row_start,
        )?;
        let (design, sampling_weights) =
            weight_windows(design, data, query, max_lag as usize + row_start, nrows, allow_gaps)?;
        let selection = complete.as_ref().map(|intact| GapSelection {
            first_time: max_lag as usize + row_start,
            complete: intact[row_start..row_end].to_vec(),
        });

        let active = intervention_f64(&query.active)?;
        let control = intervention_f64(&query.control)?;
        let treatment_delta = active - control;
        if treatment_delta == 0.0 {
            return Err(EstimationError::unsupported(
                "active and control treatment levels must differ",
            ));
        }

        let aligned = crate::temporal_block::AlignedRows {
            first_time: max_lag as usize + row_start,
            rows: nrows,
        };
        Ok((
            PreparedEstimationProblem {
                design,
                method: if modifiers.is_empty() {
                    Arc::from("temporal.linear.adjustment")
                } else {
                    conditional_method(modifiers.len())
                },
                adjustment_set: Arc::from(adj_keys),
                overlap: self.inner.overlap,
                treatment_delta,
                target_population: TargetPopulation::AllObserved,
                treatment: selected.iter().map(|&r| sample.columns[0][row_start + r]).collect(),
                active,
                control,
                treatment_levels: None,
                treatment_classification: None,
                sampling_weights,
                preparation: antecedent_data::materialize::PreparationReceipt::composed_finite(
                    selected.len(),
                )?,
            },
            aligned,
            selection,
        ))
    }

    /// Prepare a stacked panel design (no cross-unit lag windows) with unit cluster ids
    /// and per-row panel times.
    ///
    /// Returns `(problem, cluster_ids, panel_times)` where `cluster_ids[row] = unit_id`
    /// and `panel_times` are consecutive within-unit indices `0..n_unit` for the prepared
    /// (lag-aligned) rows of each unit.
    ///
    /// # Errors
    ///
    /// Empty panel, incompatible estimand, or per-unit preparation failures.
    pub fn prepare_panel(
        &self,
        panel: &antecedent_data::PanelData,
        estimand: &IdentifiedEstimand,
        query: &TemporalEffectQuery,
        indexer: &TemporalIndexer,
        split: Option<&DiscoveryEstimationSplit>,
        policy: &antecedent_core::KernelPolicy,
    ) -> Result<(PreparedEstimationProblem, Vec<u32>, Vec<i64>), EstimationError> {
        let units = self.prepare_panel_units(panel, estimand, query, indexer, split, policy)?;
        let ids: Vec<u32> = panel.units().iter().map(|unit| unit.unit_id).collect();
        self.stack_panel_units(&units.iter().collect::<Vec<_>>(), &ids)
    }

    /// Prepare every panel unit's own lag-aligned design (one [`Self::prepare`] per
    /// unit, so no lag window crosses a unit boundary), in panel order.
    ///
    /// A unit cluster bootstrap prepares once and restacks these blocks per replicate
    /// with [`Self::stack_panel_units`].
    ///
    /// # Errors
    ///
    /// Empty panel, incompatible estimand, or per-unit preparation failures.
    pub fn prepare_panel_units(
        &self,
        panel: &antecedent_data::PanelData,
        estimand: &IdentifiedEstimand,
        query: &TemporalEffectQuery,
        indexer: &TemporalIndexer,
        split: Option<&DiscoveryEstimationSplit>,
        policy: &antecedent_core::KernelPolicy,
    ) -> Result<Vec<PreparedEstimationProblem>, EstimationError> {
        if panel.unit_count() == 0 {
            return Err(EstimationError::data_msg("panel needs ≥1 unit"));
        }
        panel
            .units()
            .iter()
            .map(|unit| self.prepare(&unit.series, estimand, query, indexer, split, policy))
            .collect()
    }

    /// Stack per-unit prepared blocks into one pooled design.
    ///
    /// `cluster_ids[k]` labels every row of `units[k]`; a resampled panel passes one
    /// fresh id per draw so a unit drawn twice forms two clusters. Returns
    /// `(problem, row_cluster_ids, panel_times)` with consecutive within-block times.
    ///
    /// # Errors
    ///
    /// No blocks, mismatched ids, blocks from different designs, or design failure.
    pub fn stack_panel_units(
        &self,
        units: &[&PreparedEstimationProblem],
        cluster_ids: &[u32],
    ) -> Result<(PreparedEstimationProblem, Vec<u32>, Vec<i64>), EstimationError> {
        let Some(first) = units.first() else {
            return Err(EstimationError::data_msg("panel needs ≥1 unit"));
        };
        if cluster_ids.len() != units.len() {
            return Err(EstimationError::data_msg("one cluster id per stacked panel unit"));
        }
        let adj_keys = first.adjustment_set.to_vec();
        let total_rows: usize = units.iter().map(|unit| unit.design.nrows).sum();
        let mut all_t = Vec::with_capacity(total_rows);
        let mut all_y = Vec::with_capacity(total_rows);
        let mut all_covs: Vec<(VariableId, Vec<f64>)> =
            adj_keys.iter().map(|&id| (id, Vec::with_capacity(total_rows))).collect();
        let mut row_clusters = Vec::with_capacity(total_rows);
        let mut panel_times = Vec::with_capacity(total_rows);
        for (prep, &cluster) in units.iter().zip(cluster_ids) {
            if prep.adjustment_set.as_ref() != adj_keys.as_slice()
                || prep.design.ncols != first.design.ncols
            {
                return Err(EstimationError::data_msg(
                    "stacked panel units must share one adjustment design",
                ));
            }
            let n = prep.treatment.len();
            all_t.extend_from_slice(&prep.treatment);
            all_y.extend_from_slice(&prep.design.outcome);
            // Covariates are columns 2.. of the column-major design matrix.
            let nrows = prep.design.nrows;
            for (i, (_id, dest)) in all_covs.iter_mut().enumerate() {
                let base = (2 + i) * nrows;
                dest.extend_from_slice(&prep.design.matrix[base..base + nrows]);
            }
            row_clusters.extend(std::iter::repeat_n(cluster, n));
            // Prepared rows are consecutive in calendar time after lag alignment.
            for t_idx in 0..n {
                let t_label = i64::try_from(t_idx)
                    .map_err(|_| EstimationError::data_msg("panel time index does not fit i64"))?;
                panel_times.push(t_label);
            }
        }

        let cov_refs: Vec<(VariableId, &[f64])> =
            all_covs.iter().map(|(id, v)| (*id, v.as_slice())).collect();
        let selected: Vec<usize> = (0..all_t.len()).collect();
        let mut design = CompiledDesign::linear_adjustment(&all_t, &cov_refs, &all_y, &selected)
            .map_err(EstimationError::from)?;
        let rows = all_t.len();
        // A weighted unit's design is rooted (every column and the outcome scaled by the square
        // root of the row weight, intercept and treatment included), so restacking its raw
        // treatment next to rooted covariates would fit a different model. When any unit
        // carries sampling weights, the rooted blocks are stacked column by column instead
        // (an unweighted unit is the weight-one block of the same design).
        let sampling_weights =
            stack_sampling_weighted_design(units, &mut design, rows, first.design.ncols);

        Ok((
            PreparedEstimationProblem {
                design,
                method: Arc::from("temporal.linear.adjustment.panel"),
                adjustment_set: Arc::from(adj_keys),
                overlap: self.inner.overlap,
                treatment_delta: first.treatment_delta,
                target_population: TargetPopulation::AllObserved,
                treatment: Arc::from(all_t),
                active: first.active,
                control: first.control,
                treatment_levels: None,
                treatment_classification: None,
                sampling_weights,
                preparation: antecedent_data::materialize::PreparationReceipt::composed_finite(
                    rows,
                )?,
            },
            row_clusters,
            panel_times,
        ))
    }

    /// Fit one series' prepared design with dependence-honest uncertainty.
    ///
    /// Lag-aligned rows of one series are serially dependent (overlapping lag
    /// windows, autocorrelated residuals, MA(h−1) errors at horizon h), so neither
    /// the homoskedastic OLS SE nor an iid row bootstrap is valid here:
    ///
    /// - `se_bootstrap` (when `inner.bootstrap_replicates > 0`) is a circular-block
    ///   bootstrap over consecutive lag-aligned rows
    ///   ([`crate::temporal_block::row_block_bootstrap_vec`]); each replicate refits
    ///   the design. The block length is
    ///   [`crate::temporal_block::dependence_block_length`]: at least
    ///   [`antecedent_data::circular_block_length`] of the unfolded window
    ///   (`history + horizon` slices) and the row count, lengthened when the
    ///   treatment influence or any normal-equation score of the regression
    ///   (the residual included) is persistently dependent.
    ///   The replicate SD carries the circular fixed-b factor of that length and
    ///   the Bartlett kernel-bias factor of the treatment influence
    ///   ([`crate::temporal_block::kernel_bias_scale`]).
    /// - `se_analytic` is NaN. No analytic SE is calibrated here: the iid OLS SE
    ///   ignores the dependence, and a Newey–West HAC SE at the same bandwidth
    ///   under-covered in calibration (0.82–0.88 at nominal 0.90).
    ///
    /// `inner.se_kind` and the iid bootstrap of [`LinearAdjustmentAte`] are never used.
    ///
    /// `prep` comes from [`Self::prepare`] on one series (rows are consecutive in
    /// time; under a split, the estimation window only); `indexer` is the
    /// identification indexer that sets the structural span.
    ///
    /// # Errors
    ///
    /// Point-fit failures. Failed replicates are counted, not raised.
    pub fn fit_dependence_honest(
        &self,
        prep: &PreparedEstimationProblem,
        indexer: &TemporalIndexer,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
    ) -> Result<(EffectEstimate, TemporalDependenceSe), EstimationError> {
        if conditional_modifier_count(&prep.method).is_some() {
            return Err(refuse_conditional_bootstrap());
        }
        let rows = prep.design.nrows;
        let fitter = self.point_fitter();
        let mut workspace = EstimationWorkspace::default();
        let mut point = fitter.fit_point_kernel(prep, &mut workspace, assumptions)?;
        point.uncertainty.analytic.se = f64::NAN;

        let replicates = self.inner.inference.bootstrap_replicates;
        // The dependence-aware length refits the design for its normal-equation
        // scores and runs a Politis–White scan on each; without replicates no
        // interval is published, so the rule length stands in (the diagnostic
        // says so through `replicates_attempted == 0`).
        let block_length = if replicates > 0 {
            single_window_block_length(prep, indexer, point.scores.influence.as_deref())?
        } else {
            let structural_span = (indexer.history() as usize + indexer.horizon() as usize).max(1);
            antecedent_data::circular_block_length(structural_span, analysed_windows(prep))
        };
        let target: Vec<&[f64]> = point.scores.influence.as_deref().into_iter().collect();
        let kernel_bias = crate::temporal_block::kernel_bias_scale(&target, block_length);
        let boot = if replicates > 0 {
            // The gather buffers hold the design and outcome of one resample.
            let _gather =
                crate::util::admit_gather_scratch(ctx, rows, prep.design.ncols + 1, replicates)?;
            let mut x_boot = vec![0.0; rows * prep.design.ncols];
            let mut y_boot = vec![0.0; rows];
            let draws = crate::temporal_block::row_block_bootstrap_vec(
                rows,
                block_length,
                replicates,
                TEMPORAL_BLOCK_STREAM,
                ctx,
                |row_src| {
                    fitter
                        .ate_on_row_indices_into(
                            prep,
                            &mut workspace,
                            row_src,
                            &mut x_boot,
                            &mut y_boot,
                        )
                        .ok()
                        .map(|ate| vec![ate])
                },
            );
            draws.ensure_admitted()?;
            Some(draws)
        } else {
            None
        };
        let info = TemporalDependenceSe {
            block_length,
            rows,
            effective_rows: crate::temporal_block::score_effective_rows(
                &point.scores.influence.as_deref().into_iter().collect::<Vec<_>>(),
                block_length,
            ),
            replicates_attempted: boot.as_ref().map_or(0, |b| b.attempted),
            kernel_bias,
        };
        let boot = boot.map(|mut b| {
            b.kernel_bias = kernel_bias;
            b.se_result(0)
        });
        let mut estimate = point.with_bootstrap(boot);
        // The geometry the interval resampled, so a check of that interval
        // (`bootstrap.ci_coverage`) can reuse the length instead of re-deriving it.
        estimate.uncertainty.block.resampling =
            Some(crate::adjustment::BlockResampling { block_length, rows, kernel_bias });
        Ok((estimate, info))
    }

    /// [`Self::fit_dependence_honest`] for a design built by [`Self::prepare_with_gaps`].
    ///
    /// The circular blocks run over the original window axis, so two windows are in one block
    /// only when they are adjacent in time; a replicate keeps the intact windows its blocks
    /// cover, so a block never joins windows across a gap and the replicate size varies.
    /// The block length is the structural rule (history plus horizon, at least the cube root
    /// of the window count) on the window axis. The Bartlett kernel-bias inflation of
    /// [`Self::fit_dependence_honest`] is not applied: it is defined for consecutive scores.
    ///
    /// # Errors
    ///
    /// Point-fit failures. Failed replicates are counted, not raised.
    pub fn fit_dependence_honest_gapped(
        &self,
        prep: &PreparedEstimationProblem,
        selection: &GapSelection,
        indexer: &TemporalIndexer,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
    ) -> Result<(EffectEstimate, TemporalDependenceSe), EstimationError> {
        if conditional_modifier_count(&prep.method).is_some() {
            return Err(refuse_conditional_bootstrap());
        }
        let rows = prep.design.nrows;
        let windows = selection.complete.len();
        let fitter = self.point_fitter();
        let mut workspace = EstimationWorkspace::default();
        let mut point = fitter.fit_point_kernel(prep, &mut workspace, assumptions)?;
        point.uncertainty.analytic.se = f64::NAN;
        let structural_span = (indexer.history() as usize + indexer.horizon() as usize).max(1);
        let block_length = antecedent_data::circular_block_length(structural_span, windows);
        let replicates = self.inner.inference.bootstrap_replicates;
        let p = prep.design.ncols;
        let boot = if replicates > 0 {
            // A resample keeps at most every window, so one gather holds `windows` rows.
            let _gather = crate::util::admit_gather_scratch(ctx, windows, p + 1, replicates)?;
            let draws = crate::temporal_block::gapped_row_block_bootstrap(
                &selection.complete,
                block_length,
                replicates,
                TEMPORAL_BLOCK_STREAM,
                ctx,
                |row_src| {
                    if row_src.len() <= p {
                        return None;
                    }
                    let mut x_boot = vec![0.0; row_src.len() * p];
                    let mut y_boot = vec![0.0; row_src.len()];
                    fitter
                        .ate_on_row_indices_into(
                            prep,
                            &mut workspace,
                            row_src,
                            &mut x_boot,
                            &mut y_boot,
                        )
                        .ok()
                        .map(|ate| vec![ate])
                },
            );
            draws.ensure_admitted()?;
            Some(draws)
        } else {
            None
        };
        let info = TemporalDependenceSe {
            block_length,
            rows,
            effective_rows: crate::temporal_block::score_effective_rows(
                &point.scores.influence.as_deref().into_iter().collect::<Vec<_>>(),
                block_length,
            ),
            replicates_attempted: boot.as_ref().map_or(0, |b| b.attempted),
            kernel_bias: 1.0,
        };
        let boot = boot.map(|b| b.se_result(0));
        let mut estimate = point.with_bootstrap(boot);
        estimate.uncertainty.block.resampling = Some(crate::adjustment::BlockResampling {
            block_length,
            rows: windows,
            kernel_bias: 1.0,
        });
        Ok((estimate, info))
    }

    /// Circular-block length [`Self::fit_dependence_honest`] resamples `prep` with,
    /// so a check of that interval (`bootstrap.ci_coverage`) can resample the same
    /// blocks without running the bootstrap.
    ///
    /// # Errors
    ///
    /// Point-fit failures.
    pub fn dependence_block_length(
        &self,
        prep: &PreparedEstimationProblem,
        indexer: &TemporalIndexer,
    ) -> Result<usize, EstimationError> {
        let point = self.point_fitter().fit_point_kernel(
            prep,
            &mut EstimationWorkspace::default(),
            AssumptionSet::default(),
        )?;
        single_window_block_length(prep, indexer, point.scores.influence.as_deref())
    }

    /// The OLS point fitter of [`Self::fit_dependence_honest`] (no iid bootstrap or
    /// cluster SEs).
    fn point_fitter(&self) -> LinearAdjustmentAte {
        let mut fitter = self.inner.clone();
        fitter.inference.bootstrap_replicates = 0;
        fitter.inference.se_kind = AnalyticSeKind::Homoskedastic;
        fitter.inference.cluster_ids = None;
        fitter.inference.multiway_ids = None;
        fitter.inference.panel_times = None;
        fitter
    }

    /// Fit using the shared linear-adjustment path.
    ///
    /// This is the iid path of [`LinearAdjustmentAte`] (homoskedastic analytic SE,
    /// iid bootstrap over prepared rows). One-series temporal effects use
    /// [`Self::fit_dependence_honest`] instead.
    ///
    /// # Errors
    ///
    /// OLS / bootstrap failures.
    pub fn fit(
        &self,
        problem: &PreparedEstimationProblem,
        workspace: &mut EstimationWorkspace,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
    ) -> Result<EffectEstimate, EstimationError> {
        if conditional_modifier_count(&problem.method).is_none() {
            return self.inner.fit_kernel(problem, workspace, ctx, assumptions);
        }
        if self.inner.inference.bootstrap_replicates > 0 {
            return Err(refuse_conditional_bootstrap());
        }
        self.fit_conditional_point(problem, workspace, assumptions)
    }

    /// The conditional effect of a design built with declared modifiers and its delta-method
    /// standard error.
    ///
    /// The treatment coefficient of the centred interaction design is the conditional effect; its
    /// analytic variance carries the modifier-mean term the plain coefficient variance omits.
    fn fit_conditional_point(
        &self,
        problem: &PreparedEstimationProblem,
        workspace: &mut EstimationWorkspace,
        assumptions: AssumptionSet,
    ) -> Result<EffectEstimate, EstimationError> {
        let modifiers =
            conditional_modifier_count(&problem.method).ok_or(EstimationError::Unsupported {
                message: "a conditional fit needs a design built with declared effect modifiers",
            })?;
        let kind = self.inner.inference.se_kind;
        let mut point =
            self.point_fitter_with(kind).fit_point_kernel(problem, workspace, assumptions)?;
        let variance = conditional_effect_variance(&problem.design, modifiers, kind)?;
        point.uncertainty.analytic.se = variance.max(0.0).sqrt() * problem.treatment_delta.abs();
        Ok(point)
    }

    fn point_fitter_with(&self, kind: AnalyticSeKind) -> LinearAdjustmentAte {
        let mut fitter = self.point_fitter();
        fitter.inference.se_kind = kind;
        fitter
    }
}

fn refuse_conditional_bootstrap() -> EstimationError {
    EstimationError::refused_detail(
        antecedent_core::reason_code!("route_not_supported"),
        "temporal_adjustment.conditional_bootstrap",
        "the conditional effect over declared modifiers resamples the modifier mean with the \
         regression, which the iid row bootstrap of this fit does not; the one-series interval is \
         the block bootstrap of the temporal conditional effect, and this fit reports the \
         analytic delta-method standard error only",
    )
}

/// Method tag of a design that carries the conditional (marginal over the modifier set) effect;
/// the number of declared modifiers follows the marker.
const CONDITIONAL_METHOD: &str = "temporal.linear.adjustment.conditional";
const CONDITIONAL_MARKER: &str = "/modifiers=";

fn conditional_method(modifiers: usize) -> Arc<str> {
    Arc::from(format!("{CONDITIONAL_METHOD}{CONDITIONAL_MARKER}{modifiers}"))
}

/// The number of declared modifiers of a conditional design, `None` for the average-effect design.
fn conditional_modifier_count(method: &str) -> Option<usize> {
    method
        .strip_prefix(CONDITIONAL_METHOD)
        .and_then(|rest| rest.strip_prefix(CONDITIONAL_MARKER))
        .and_then(|count| count.parse().ok())
}

/// The effect modifiers a query declares, checked.
///
/// A modifier set asks for the conditional effect (the marginal effect over the modifier
/// distribution on the lag-aligned windows), which is the treatment coefficient of the
/// interaction regression with the modifiers centred at their window means. Each modifier is
/// named once and is neither the treatment nor the outcome. Sampling weights are not read by
/// the interaction design (its centring would have to be the weighted mean), so a weighted
/// series is refused rather than answered unweighted.
///
/// # Errors
///
/// `route_not_supported` for a repeated, treatment or outcome modifier; `route_unsupported`
/// sampling-weights refusal for a weighted series.
fn checked_effect_modifiers<'q>(
    query: &'q TemporalEffectQuery,
    data: &TimeSeriesData,
) -> Result<&'q [VariableId], EstimationError> {
    let modifiers: &[VariableId] = query.effect_modifiers.as_ref();
    if modifiers.is_empty() {
        return Ok(modifiers);
    }
    let repeated = modifiers.iter().enumerate().any(|(i, m)| modifiers[..i].contains(m));
    if repeated || modifiers.contains(&query.treatment) || modifiers.contains(&query.outcome) {
        return Err(EstimationError::refused_detail(
            antecedent_core::reason_code!("route_not_supported"),
            "temporal_adjustment.effect_modifiers_invalid",
            "an effect modifier must be named once and be neither the treatment nor the outcome",
        ));
    }
    if data.storage().weights().is_some() {
        return Err(crate::sampling_weights::unsupported_route(
            "the conditional effect over declared modifiers centres each modifier at its window \
             mean, which a weighted series would have to centre at the weighted mean; the \
             interaction design does not read the series' sampling weights",
        ));
    }
    Ok(modifiers)
}

/// Fit rows end at the selected source windows. The interaction design uses
/// `[1 | T | W_c | T x W_c | Z]` and centers modifiers over those same rows.
fn selected_window_design(
    columns: &[&[f64]],
    covariates: &[VariableId],
    modifiers: usize,
    selected: &[usize],
    row_start: usize,
) -> Result<CompiledDesign, EstimationError> {
    use antecedent_core::execution_attempt::{PhysicalEvent, record_physical};

    let nrows = selected.len();
    if nrows == 0 {
        return Err(antecedent_stats::StatsError::Shape { message: "empty design" }.into());
    }
    let ncols = 2 + covariates.len() + modifiers;
    let cells = nrows
        .checked_mul(ncols)
        .ok_or_else(|| EstimationError::data_msg("design size overflow"))?;
    let mut matrix: Arc<[f64]> = (0..cells).map(|_| 0.0).collect();
    record_physical(PhysicalEvent::Allocation, 1);
    record_physical(PhysicalEvent::AllocatedBytes, size_of_val(matrix.as_ref()) as u64);
    let values = Arc::get_mut(&mut matrix).expect("new design has exactly one owner");
    let copy = |destination: &mut [f64], source: &[f64]| {
        for (value, &row) in destination.iter_mut().zip(selected) {
            *value = source[row_start + row];
        }
    };
    values[..nrows].fill(1.0);
    copy(&mut values[nrows..2 * nrows], columns[0]);
    for (index, source) in columns[2..].iter().enumerate() {
        let column = 2 + index + if index < modifiers { 0 } else { modifiers };
        copy(&mut values[column * nrows..(column + 1) * nrows], source);
    }
    for index in 0..modifiers {
        let centered = (index + 2) * nrows;
        let interaction = centered + modifiers * nrows;
        let mean = values[centered..centered + nrows].iter().sum::<f64>() / nrows as f64;
        for row in 0..nrows {
            values[centered + row] -= mean;
            values[interaction + row] = values[nrows + row] * values[centered + row];
        }
    }
    let outcome: Arc<[f64]> = selected.iter().map(|&row| columns[1][row_start + row]).collect();
    record_physical(PhysicalEvent::Allocation, 1);
    record_physical(PhysicalEvent::AllocatedBytes, size_of_val(outcome.as_ref()) as u64);
    record_physical(PhysicalEvent::Copy, (2 + covariates.len()) as u64);
    record_physical(PhysicalEvent::CopiedBytes, (nrows * (2 + covariates.len()) * 8) as u64);
    let roles = [DesignColumnRole::Intercept, DesignColumnRole::Treatment].into_iter().chain(
        covariates[..modifiers].iter().chain(covariates).copied().map(DesignColumnRole::Covariate),
    );
    Ok(CompiledDesign {
        nrows,
        ncols,
        matrix,
        outcome,
        columns: DesignColumnMap::from_roles(roles),
        row_selection: Arc::from(selected),
        contrasts: Vec::new(),
        smooths: Vec::new(),
        standardization: StandardizationRecord::default(),
    })
}

/// Coefficient-scale variance of the marginal conditional effect of a conditional design.
///
/// The effect is `theta = beta_T + beta_{TW}' mu_W`, estimated at the window mean of the
/// modifiers. The regression is centred at that mean, so `theta_hat` is the treatment
/// coefficient and its influence function is
/// `[(X'X)^-1 x_i]_T e_i + beta_{TW}' (W_i - W_bar) / n`: the regression part plus the
/// estimation of the modifier mean. Rows are treated as independent, so serial dependence is
/// not in this variance; the dependence-aware interval of the one-series conditional effect is
/// the block bootstrap of the facade.
///
/// `Homoskedastic` uses the classical `sigma^2 = RSS / (n - p)` for the regression part (the
/// two parts are uncorrelated under `E[e | x] = 0`); `Hc0` is `sum u_i^2` and `Hc1` rescales by
/// `n / (n - p)`.
///
/// # Errors
///
/// A singular design, fewer rows than coefficients, or an unsupported covariance kind.
fn conditional_effect_variance(
    design: &CompiledDesign,
    modifiers: usize,
    kind: AnalyticSeKind,
) -> Result<f64, EstimationError> {
    let n = design.nrows;
    let p = design.ncols;
    if n <= p {
        return Err(EstimationError::data_msg(
            "too few aligned rows for the variance of a temporal conditional effect",
        ));
    }
    let x = &design.matrix;
    let mut workspace = antecedent_stats::LeastSquaresWorkspace::default();
    let fit = SequentialRegression::solve_design(x, n, p, &design.outcome, None, &mut workspace)
        .map_err(EstimationError::from)?;
    let coefficients = fit.coefficients;
    let residuals: Vec<f64> = (0..n)
        .map(|i| design.outcome[i] - (0..p).map(|c| x[c * n + i] * coefficients[c]).sum::<f64>())
        .collect();
    let inverse = crate::util::xtx_inverse(x, n, p).ok_or_else(|| {
        EstimationError::data_msg("the temporal conditional design is rank deficient")
    })?;
    let nf = n as f64;
    // Treatment row of (X'X)^-1 applied to x_i, and the centred-modifier term of the mean.
    let a_i = |i: usize| -> f64 { (0..p).map(|c| inverse[p + c] * x[c * n + i]).sum::<f64>() };
    let mean_term = |i: usize| -> f64 {
        (0..modifiers).map(|j| coefficients[2 + modifiers + j] * x[(2 + j) * n + i]).sum::<f64>()
            / nf
    };
    let rss: f64 = residuals.iter().map(|e| e * e).sum();
    let variance = match kind {
        AnalyticSeKind::Homoskedastic => {
            // The regression and the modifier mean are uncorrelated under `E[e | x] = 0`.
            let mean_part: f64 = (0..n).map(|i| mean_term(i).powi(2)).sum();
            rss / (nf - p as f64) * inverse[p + 1] + mean_part
        }
        AnalyticSeKind::Hc0 | AnalyticSeKind::Hc1 => {
            let sum: f64 = (0..n).map(|i| (a_i(i) * residuals[i] + mean_term(i)).powi(2)).sum();
            if kind == AnalyticSeKind::Hc1 { sum * nf / (nf - p as f64) } else { sum }
        }
        _ => {
            return Err(EstimationError::refused_detail(
                antecedent_core::reason_code!("route_not_supported"),
                "temporal_adjustment.conditional_covariance_kind",
                format!(
                    "the conditional effect over declared modifiers reports a homoskedastic, \
                     HC0 or HC1 delta-method variance; `{}` is not read",
                    kind.as_str()
                ),
            ));
        }
    };
    Ok(variance)
}

/// Multi-step schedules identify a contrast over *every* treatment-time node;
/// this estimator regresses a single treatment column and cannot honor that
/// estimand — refuse rather than estimate a one-node proxy.
fn refuse_multi_step_schedule(
    policy: &antecedent_core::TemporalPolicy,
) -> Result<(), EstimationError> {
    match policy {
        antecedent_core::TemporalPolicy::Dynamic { active_at, .. } if active_at.len() != 1 => {
            Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "TemporalPolicy::Dynamic with multiple active steps is not supported by \
                 temporal linear adjustment (use a single-step schedule)",
            ))
        }
        antecedent_core::TemporalPolicy::Sustained { from, until } if until > from => {
            Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "TemporalPolicy::Sustained spanning multiple steps is not supported by \
                 temporal linear adjustment: the identified estimand contrasts every \
                 treatment-time node, and a single-column regression would silently \
                 estimate a one-node proxy. Use a single-step window (from == until).",
            ))
        }
        _ => Ok(()),
    }
}

/// Marker between a variable name and its lag in temporal coefficient names
/// (`coef_pressure@lag1`). Names carrying it bind prior transfer by lag.
pub(crate) const TEMPORAL_COEF_LAG_MARKER: &str = "@lag";

/// Whether a durable coefficient name carries a temporal lag coordinate.
#[must_use]
pub fn is_temporal_coefficient_name(name: &str) -> bool {
    name.contains(TEMPORAL_COEF_LAG_MARKER)
}

/// Durable, lag-aware coefficient names for the design [`TemporalLinearAdjustment::prepare`]
/// builds: `intercept`, `coef_<treatment>@lag<k>`, then `coef_<covariate>@lag<k>` in
/// adjustment order. Lags are relative to the design's sample anchor (the latest queried
/// outcome), i.e. they are the regression coordinates a transferred coefficient binds to.
///
/// # Errors
///
/// The same offset / indexer failures as `prepare`.
pub fn temporal_coefficient_names(
    data: &TimeSeriesData,
    estimand: &IdentifiedEstimand,
    query: &TemporalEffectQuery,
    indexer: &TemporalIndexer,
) -> Result<Arc<[Arc<str>]>, EstimationError> {
    use antecedent_data::TableView;
    let schema = data.schema();
    let name = |id: VariableId| {
        schema.get(id).map_or_else(|_| format!("var_{}", id.raw()), |v| v.name.as_ref().to_string())
    };
    let sample_anchor = outcome_sample_anchor(data.time_index(), query)?.max(0);
    let t_lag =
        offset_to_lag(query.try_treatment_offset()?.checked_sub(sample_anchor).ok_or_else(
            || EstimationError::unsupported("treatment offset exceeds the temporal lag range"),
        )?)?;
    let mut names: Vec<Arc<str>> = vec![
        Arc::from("intercept"),
        Arc::from(format!(
            "coef_{}{TEMPORAL_COEF_LAG_MARKER}{}",
            name(query.treatment),
            t_lag.raw()
        )),
    ];
    for &dense_var in estimand.adjustment_set.iter() {
        let key = indexer.key_of(dense_var.raw())?;
        let lag = offset_to_lag(key.offset - sample_anchor)?;
        names.push(Arc::from(format!(
            "coef_{}{TEMPORAL_COEF_LAG_MARKER}{}",
            name(key.variable),
            lag.raw()
        )));
    }
    Ok(Arc::from(names))
}

/// History, action time, censoring and assignment weights, and horizon admitted
/// together. The horizon is the operator's; a step count is only what that
/// horizon covers after the cadence check.
#[allow(
    dead_code,
    reason = "the adjustment reads the horizon steps; action time and weights are admitted with it"
)]
struct AdmittedTemporalHistory {
    history: HistoryConstruction,
    action: ActionTiming,
    weights: CensoringAssignmentWeight,
}

#[allow(
    dead_code,
    reason = "tests read the admitted history, action time, and weights beside the horizon"
)]
impl AdmittedTemporalHistory {
    const fn horizon(&self) -> Horizon {
        self.history.frame().horizon()
    }

    const fn history(&self) -> HistoryWindow {
        self.history.history()
    }

    const fn action_ns(&self) -> u64 {
        self.action.at_ns()
    }

    const fn censoring(&self) -> f64 {
        self.weights.censoring()
    }

    const fn assignment(&self) -> f64 {
        self.weights.assignment()
    }

    /// Ticks from the origin to the admitted horizon end.
    ///
    /// # Errors
    ///
    /// The tick count does not fit in `u32`.
    fn horizon_steps(&self) -> Result<u32, EstimationError> {
        let ticks = self.horizon().end_ns() / self.history.frame().interval_ns();
        u32::try_from(ticks)
            .map_err(|_| EstimationError::unsupported("admitted horizon does not fit in u32 steps"))
    }
}

/// Admit `horizon` with the history, action time, and weights the operators record.
///
/// # Errors
///
/// The history operators refuse the cadence, the horizon, the initial law, the
/// action time, or a weight.
#[must_use = "a refused history is not a horizon"]
fn admit_temporal_history(
    cadence: &TimeIndex,
    horizon: Horizon,
    initial_law: InitialLaw,
    history: HistoryWindow,
    action_ns: u64,
    censoring: f64,
    assignment: f64,
) -> Result<AdmittedTemporalHistory, EstimationError> {
    let history =
        HistoryConstruction::try_new(cadence.clone(), horizon, initial_law.clone(), history)
            .map_err(|error| history_operator_refusal(&error))?;
    let action = ActionTiming::try_new(cadence.clone(), horizon, initial_law.clone(), action_ns)
        .map_err(|error| history_operator_refusal(&error))?;
    let weights = CensoringAssignmentWeight::try_new(
        cadence.clone(),
        horizon,
        initial_law,
        censoring,
        assignment,
    )
    .map_err(|error| history_operator_refusal(&error))?;
    Ok(AdmittedTemporalHistory { history, action, weights })
}

fn history_operator_refusal(error: &HistoryOperatorError) -> EstimationError {
    EstimationError::HistoryOperator(HistoryOperatorFault(error.clone()))
}

/// Nanosecond end of `horizon_steps` on `cadence`.
///
/// An irregular cadence has no tick the end can land on. The end passed to the
/// operator is then off the cadence, and the operator refuses it.
///
/// # Errors
///
/// `horizon_steps` times the regular interval does not fit in `u64`.
fn query_horizon_end(cadence: &TimeIndex, horizon_steps: u32) -> Result<Horizon, EstimationError> {
    let SamplingRegularity::Regular { interval_ns } = cadence.regularity else {
        return Ok(Horizon::ending_at(1));
    };
    let end_ns = u64::from(horizon_steps)
        .checked_mul(interval_ns)
        .ok_or(EstimationError::unsupported("horizon end in nanoseconds does not fit in u64"))?;
    Ok(Horizon::ending_at(end_ns))
}

/// Sample anchor of `query`: one less than the horizon the operators admitted.
///
/// # Errors
///
/// The operators refuse the query horizon on `cadence`.
fn outcome_sample_anchor(
    cadence: &TimeIndex,
    query: &TemporalEffectQuery,
) -> Result<i32, EstimationError> {
    let history = match query.max_history_lag {
        Some(lag) => HistoryWindow::max_lag(lag),
        // With no declared cap the planner retains every tick the series has.
        None => HistoryWindow::planner_default().resolve(u32::try_from(cadence.length).map_err(
            |_| EstimationError::unsupported("series length exceeds temporal history range"),
        )?),
    };
    let admitted = admit_temporal_history(
        cadence,
        query_horizon_end(cadence, query.horizon_steps)?,
        InitialLaw::contemporaneous_observed(),
        history,
        0,
        1.0,
        1.0,
    )?;
    let steps = admitted.horizon_steps()?;
    let offset = steps
        .checked_sub(1)
        .ok_or_else(|| EstimationError::unsupported("empty temporal history"))?;
    i32::try_from(offset)
        .map_err(|_| EstimationError::unsupported("temporal history offset exceeds i32"))
}

pub(crate) fn offset_to_lag(offset: i32) -> Result<Lag, EstimationError> {
    if offset > 0 {
        return Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("route_not_supported"),
            "positive offsets (future treatment/outcome) unsupported for temporal adjustment",
        ));
    }
    let lag = u32::try_from(-offset)
        .map_err(|_| EstimationError::unsupported("offset does not fit lag"))?;
    Ok(Lag::from_raw(lag))
}

/// Posterior-mean coefficients under an isotropic Gaussian prior of standard
/// deviation `scale` on every non-intercept column, using the least-squares
/// residual variance of `ols_coef` as a plug-in. Solved as the ridge-augmented
/// least-squares problem; the intercept column (the first) is unpenalized.
#[path = "temporal_adjustment_slopes.rs"]
mod slopes;
#[cfg(test)]
use slopes::slope_ridge_coefficients;
pub use slopes::{
    NestedDirectFitMoments, TemporalConditionalFit, TemporalSlopeSpec, nested_direct_fit_moments,
    temporal_conditional_marginal_effect, temporal_conditional_marginal_effect_with_gaps,
    temporal_conditional_marginal_fit, temporal_linear_slopes,
};

/// Stack already rooted unit designs when any unit carries sampling weights.
/// Raw treatment columns must not be mixed with rooted covariates.
fn stack_sampling_weighted_design(
    units: &[&PreparedEstimationProblem],
    design: &mut CompiledDesign,
    rows: usize,
    ncols: usize,
) -> Option<crate::sampling_weights::SamplingWeightRecord> {
    if units.iter().any(|unit| unit.sampling_weights.is_some()) {
        let mut matrix = vec![0.0; rows * ncols];
        let mut outcome = Vec::with_capacity(rows);
        let mut offset = 0;
        for unit in units {
            let nrows = unit.design.nrows;
            for column in 0..ncols {
                matrix[column * rows + offset..column * rows + offset + nrows]
                    .copy_from_slice(&unit.design.matrix[column * nrows..(column + 1) * nrows]);
            }
            outcome.extend_from_slice(&unit.design.outcome);
            offset += nrows;
        }
        design.matrix = Arc::from(matrix);
        design.outcome = Arc::from(outcome);
        let mut record = crate::sampling_weights::SamplingWeightRecord {
            rows_used: 0,
            zero_weight_rows: 0,
            effective_sample_size: 0.0,
            weight_sum: 0.0,
        };
        for unit in units {
            let unit_record =
                unit.sampling_weights.unwrap_or(crate::sampling_weights::SamplingWeightRecord {
                    rows_used: unit.design.nrows as u64,
                    zero_weight_rows: 0,
                    effective_sample_size: unit.design.nrows as f64,
                    weight_sum: unit.design.nrows as f64,
                });
            record.rows_used += unit_record.rows_used;
            record.zero_weight_rows += unit_record.zero_weight_rows;
            record.effective_sample_size += unit_record.effective_sample_size;
            record.weight_sum += unit_record.weight_sum;
        }
        Some(record)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use antecedent_core::{
        CausalSchemaBuilder, DistributionRef, ExecutionContext, HistoryWindow, InitialLaw, Lag,
        MeasurementSpec, PredicateExpr, RoleHint, SmallRoleSet, TargetPopulation,
        TemporalEffectQuery, TemporalPolicy, ValueType, VariableId,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
        TimeSeriesData, ValidityBitmap,
    };
    use antecedent_graph::{TemporalDag, ensure_lagged};
    use antecedent_identify::TemporalBackdoorIdentifier;
    use antecedent_model::history_operators::Horizon;

    use super::*;

    #[test]
    fn ridge_coefficients_refuse_saturated_residual_variance() {
        let mut saturated = vec![0.0; 64];
        for i in 0..8 {
            saturated[i * 8 + i] = 1.0;
        }
        assert!(
            slope_ridge_coefficients(&saturated, 8, 8, &[1.0; 8], &[1.0; 8], 1.0, "invalid")
                .is_err()
        );
        let mut identified = vec![0.0; 72];
        for i in 0..8 {
            identified[i * 9 + i] = 1.0;
        }
        let mut y = [0.0; 9];
        y[8] = 1.0;
        assert!(slope_ridge_coefficients(&identified, 9, 8, &y, &[0.0; 8], 1.0, "invalid").is_ok());
    }

    fn series() -> (TimeSeriesData, TemporalDag) {
        let n = 240usize;
        let mut b = CausalSchemaBuilder::new();
        b.add_variable(
            "x",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        b.add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let mut x = vec![0.0; n];
        let mut y = vec![0.0; n];
        for t in 1..n {
            x[t] = ((t as f64) * 0.07).sin();
            y[t] = 0.8 * x[t - 1] + 0.1 * (0.19 * t as f64).cos();
        }
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(0),
                    Arc::from(x),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(1),
                    Arc::from(y),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
        ];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        let data = TimeSeriesData::try_new(
            storage,
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
        )
        .unwrap();
        let mut g = TemporalDag::empty();
        let x1 = ensure_lagged(&mut g, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
        let y0 = ensure_lagged(&mut g, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
        g.insert_directed(x1, y0).unwrap();
        (data, g)
    }

    #[test]
    fn the_adjustment_horizon_is_the_operator_horizon() {
        let cadence =
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 10 }, length: 4 };
        let horizon = Horizon::ending_at(40);
        let admitted = admit_temporal_history(
            &cadence,
            horizon,
            InitialLaw::contemporaneous_observed(),
            HistoryWindow::max_lag(2),
            20,
            1.0,
            0.5,
        )
        .unwrap();
        assert_eq!(admitted.horizon(), horizon);
        assert_eq!(admitted.horizon().end_ns(), 40);
        assert_eq!(admitted.horizon_steps().unwrap(), 4);
        assert_eq!(admitted.history(), HistoryWindow::max_lag(2));
        assert_eq!(admitted.action_ns(), 20);
        assert_eq!(admitted.censoring().to_bits(), 1.0f64.to_bits());
        assert_eq!(admitted.assignment().to_bits(), 0.5f64.to_bits());

        let (data, g) = series();
        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::pulse(-1))
                .with_horizon_steps(1)
                .with_max_history_lag(Some(1));
        let id_res = TemporalBackdoorIdentifier::new().identify_temporal(&g, &query).unwrap();
        let steps = outcome_sample_anchor(data.time_index(), &query).unwrap();
        assert_eq!(steps, query.outcome_offset().unwrap());
        let estimand = id_res.result.estimands.first().unwrap();
        TemporalLinearAdjustment::new()
            .prepare(
                &data,
                estimand,
                &query,
                &id_res.indexer,
                None,
                &ExecutionContext::for_tests(1).kernel_policy,
            )
            .unwrap();
    }

    #[test]
    fn an_off_cadence_horizon_is_refused() {
        let cadence =
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 10 }, length: 4 };
        let Err(error) = admit_temporal_history(
            &cadence,
            Horizon::ending_at(25),
            InitialLaw::contemporaneous_observed(),
            HistoryWindow::planner_default(),
            0,
            1.0,
            1.0,
        ) else {
            panic!("an off-cadence horizon was admitted");
        };
        let message = error.to_string();
        assert!(message.contains("crosses the cadence"), "{message}");
        assert!(message.contains("25"), "{message}");

        let (data, g) = series();
        let irregular = TimeSeriesData::try_new(
            data.storage().clone(),
            TimeIndex {
                regularity: SamplingRegularity::Irregular,
                length: data.time_index().length,
            },
        )
        .unwrap();
        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::pulse(-1))
                .with_horizon_steps(1)
                .with_max_history_lag(Some(1));
        let id_res = TemporalBackdoorIdentifier::new().identify_temporal(&g, &query).unwrap();
        let route_error = TemporalLinearAdjustment::new()
            .prepare(
                &irregular,
                id_res.result.estimands.first().unwrap(),
                &query,
                &id_res.indexer,
                None,
                &ExecutionContext::for_tests(1).kernel_policy,
            )
            .unwrap_err();
        let route_message = route_error.to_string();
        assert!(route_message.contains("crosses the cadence"), "{route_message}");
    }

    #[test]
    fn recovers_lagged_effect() {
        let (data, g) = series();
        let q = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
            .with_policy(TemporalPolicy::pulse(-1))
            .with_horizon_steps(1)
            .with_max_history_lag(Some(1));
        let id_res = TemporalBackdoorIdentifier::new().identify_temporal(&g, &q).unwrap();
        let estimand = id_res.result.estimands.first().unwrap();
        let est = TemporalLinearAdjustment::new();
        let prep = est
            .prepare(
                &data,
                estimand,
                &q,
                &id_res.indexer,
                None,
                &ExecutionContext::for_tests(1).kernel_policy,
            )
            .unwrap();
        let mut ws = EstimationWorkspace::default();
        let ctx = ExecutionContext::for_tests(1);
        let mut est2 = TemporalLinearAdjustment::new();
        est2.inner.inference.bootstrap_replicates = 0;
        let effect = est2.fit(&prep, &mut ws, &ctx, id_res.result.required_assumptions).unwrap();
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/estimate/temporal_adjustment/expected.json"
        ))
        .unwrap();
        let expected = fixture["reference"]["coefficient"].as_f64().unwrap();
        let tolerance = fixture["acceptance"]["atol"].as_f64().unwrap();
        assert!(
            (effect.ate - expected).abs() <= tolerance,
            "ate={} expected {expected}",
            effect.ate
        );
    }

    #[test]
    fn dependence_block_length_is_the_published_interval_block() {
        let (data, g) = series();
        let q = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
            .with_policy(TemporalPolicy::pulse(-1))
            .with_horizon_steps(1)
            .with_max_history_lag(Some(1));
        let id_res = TemporalBackdoorIdentifier::new().identify_temporal(&g, &q).unwrap();
        let estimand = id_res.result.estimands.first().unwrap();
        let ctx = ExecutionContext::for_tests(3);
        let mut est = TemporalLinearAdjustment::new();
        est.inner.inference.bootstrap_replicates = 8;
        let prep =
            est.prepare(&data, estimand, &q, &id_res.indexer, None, &ctx.kernel_policy).unwrap();
        let (_, info) =
            est.fit_dependence_honest(&prep, &id_res.indexer, &ctx, AssumptionSet::new()).unwrap();
        // A check of the interval (no replicates of its own) resamples the same blocks.
        est.inner.inference.bootstrap_replicates = 0;
        let block = est.dependence_block_length(&prep, &id_res.indexer).unwrap();
        assert_eq!(block, info.block_length);
        // The smooth residual is persistent, so its normal-equation score lengthens
        // the blocks past the n^(1/3) rule.
        assert!(block > antecedent_data::circular_block_length(2, info.rows), "block={block}");
    }

    #[test]
    fn estimation_split_rows_read_no_discovery_observation() {
        use antecedent_core::execution_attempt::{PhysicalEvent, observe_execution};
        let (data, g) = series();
        let q = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
            .with_policy(TemporalPolicy::pulse(-1))
            .with_horizon_steps(1)
            .with_max_history_lag(Some(1));
        let id_res = TemporalBackdoorIdentifier::new().identify_temporal(&g, &q).unwrap();
        let estimand = id_res.result.estimands.first().unwrap();
        let est = TemporalLinearAdjustment::new();
        let policy = &ExecutionContext::for_tests(1).kernel_policy;
        // Discovery [0, 99), embargo [99, 100), estimation [100, 240). max_lag = 1, so a
        // gap of 0 would leak across that embargo. Prepared row r spans [r, r + 1].
        let split = DiscoveryEstimationSplit::from_sizes(240, 99, 1, 140).unwrap();
        let leaked = DiscoveryEstimationSplit::from_sizes(240, 100, 0, 140).unwrap();
        let error = est
            .prepare_aligned(&data, estimand, &q, &id_res.indexer, Some(&leaked), policy)
            .expect_err("a zero gap leaks across the lag embargo");
        assert!(error.to_string().contains("embargo"), "{error}");
        let preparation = observe_execution(|| {
            est.prepare_aligned(&data, estimand, &q, &id_res.indexer, Some(&split), policy)
        });
        let (prep, aligned) = preparation.result.unwrap();
        // One matrix and one outcome, both built directly from the series.
        assert_eq!(preparation.report.physical(PhysicalEvent::Allocation), Some(2));
        let numeric_bytes = (prep.design.nrows * (prep.design.ncols + 1) * 8) as u64;
        assert_eq!(preparation.report.physical(PhysicalEvent::AllocatedBytes), Some(numeric_bytes),);
        // First row's window is [100, 101] (lagged regressor at time 100, no discovery
        // time), so it ends at 101; the last row's window ends at the series end (239).
        assert_eq!(aligned.first_time, 101);
        assert_eq!(aligned.rows, 139);
        assert_eq!(aligned.first_time + aligned.rows, 240);
        assert_eq!(prep.design.nrows, 139);
    }

    #[test]
    fn a_split_declared_for_another_series_length_is_refused() {
        let (data, g) = series();
        let q = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
            .with_policy(TemporalPolicy::pulse(-1))
            .with_horizon_steps(1)
            .with_max_history_lag(Some(1));
        let id_res = TemporalBackdoorIdentifier::new().identify_temporal(&g, &q).unwrap();
        let estimand = id_res.result.estimands.first().unwrap();
        let est = TemporalLinearAdjustment::new();
        let policy = &ExecutionContext::for_tests(1).kernel_policy;
        let stale = DiscoveryEstimationSplit::from_sizes(120, 49, 1, 70).unwrap();
        let error = est
            .prepare_aligned(&data, estimand, &q, &id_res.indexer, Some(&stale), policy)
            .expect_err("a split of 120 rows cannot separate a 240-row series");
        assert!(error.to_string().contains("series_len"), "{error}");
    }

    #[test]
    fn rejects_planned_target_populations() {
        let (data, g) = series();
        let base =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::pulse(-1))
                .with_horizon_steps(1)
                .with_max_history_lag(Some(1));
        let id_res = TemporalBackdoorIdentifier::new().identify_temporal(&g, &base).unwrap();
        let estimand = id_res.result.estimands.first().unwrap();
        let est = TemporalLinearAdjustment::new();
        let policy = &ExecutionContext::for_tests(1).kernel_policy;
        for population in [
            TargetPopulation::Treated,
            TargetPopulation::Predicate(PredicateExpr::named("cohort_a")),
            TargetPopulation::CustomDistribution(DistributionRef::from_raw(1)),
        ] {
            let q = base.clone().with_target_population(population);
            let err = est.prepare(&data, estimand, &q, &id_res.indexer, None, policy).unwrap_err();
            assert!(matches!(err, EstimationError::TargetPopulation));
        }
    }
    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "the fixture builds the schema, series and storage inline before the moment assertions"
    )]
    #[allow(
        clippy::float_cmp,
        reason = "the intercept moment is the exact integer row count, summed from ones"
    )]
    fn nested_direct_moments_solve_to_the_fitted_slope() {
        let n = 80usize;
        let mut b = CausalSchemaBuilder::new();
        for (name, role) in [
            ("t", RoleHint::TreatmentCandidate),
            ("m", RoleHint::Context),
            ("y", RoleHint::OutcomeCandidate),
        ] {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(role),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let mut t = vec![0.0; n];
        let mut m = vec![0.0; n];
        let mut y = vec![0.0; n];
        for step in 1..n {
            t[step] = ((step as f64) * 0.17).sin();
            m[step] = 0.3 * t[step] + ((step as f64) * 0.41).cos();
            y[step] = 1.4 * t[step - 1] + 0.7 * m[step] + 0.01 * ((step as f64) * 0.09).sin();
        }
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(0),
                    Arc::from(t),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(1),
                    Arc::from(m),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(2),
                    Arc::from(y),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
        ];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        let data = TimeSeriesData::try_new(
            storage,
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
        )
        .unwrap();
        let estimand = antecedent_expr::IdentifiedEstimand::new(
            "backdoor.adjustment",
            Arc::from([]),
            Arc::from([]),
            Arc::from([]),
            antecedent_expr::ExprId::from_raw(0),
            None,
        );
        let indexer = TemporalIndexer::new(3, 1, 1).unwrap();
        let policy = ExecutionContext::for_tests(1).kernel_policy;
        for prior in [None, Some(10.0)] {
            let moments = nested_direct_fit_moments(
                &data,
                VariableId::from_raw(0),
                VariableId::from_raw(1),
                VariableId::from_raw(2),
                &policy,
                prior,
            )
            .unwrap();
            assert_eq!(moments.gram[0], moments.complete_case_rows as f64);
            let (_, slopes) = temporal_linear_slopes(
                &data,
                &estimand,
                &indexer,
                &TemporalSlopeSpec {
                    outcome: VariableId::from_raw(2),
                    treatments: &[VariableId::from_raw(0), VariableId::from_raw(1)],
                    treatment_offset: -1,
                    outcome_offset: 0,
                    contemporaneous: &[VariableId::from_raw(1)],
                },
                &policy,
                prior,
            )
            .unwrap();
            let beta = solve_moments(moments.gram, moments.outcome_cross).unwrap();
            let delta = 1.0 - 0.0;
            assert!(
                (beta[1] * delta - slopes[0] * delta).abs()
                    <= 1e-8 * (slopes[0] * delta).abs().max(1.0),
                "prior={prior:?} solved={} fitted={}",
                beta[1] * delta,
                slopes[0] * delta
            );
        }
    }

    fn solve_moments(gram: [f64; 9], cross: [f64; 3]) -> Option<[f64; 3]> {
        let rows: [[f64; 3]; 3] =
            std::array::from_fn(|r| [gram[3 * r], gram[3 * r + 1], gram[3 * r + 2]]);
        let inverse = crate::util::invert_fixed(&rows)?;
        Some(std::array::from_fn(|r| (0..3).map(|c| inverse[r][c] * cross[c]).sum()))
    }
}
