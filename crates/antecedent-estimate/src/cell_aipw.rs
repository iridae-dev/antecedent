//! Cell-saturated AIPW for discrete joint `Set` interventions.
//!
//! A multinomial-logit propensity over the `2^k` cells and a per-cell outcome
//! model, on the common adjustment set already certified. Interaction
//! contrasts are identified; they are not structurally zero.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(
    test,
    allow(
        clippy::cast_possible_truncation,
        reason = "test fixtures compare exact constants and index with small literals"
    )
)]

use std::sync::Arc;

use antecedent_core::{OutcomeFunctional, VariableId};
use antecedent_data::TabularData;
use antecedent_stats::{DenseLinearAlgebra, FaerBackend, GlmOptions};

use crate::aipw::predict_colmajor;
use crate::arm::TreatmentArm;
use crate::crossfit_aipw::{DEFAULT_AIPW_FOLDS, thresholds_of};
use crate::crossfit_plan::{
    CrossfitPlan, FoldRows, FoldSource, SHARED_FOLD_ID_ERRORS, rows_colmajor,
};
use crate::error::EstimationError;
use crate::overlap::OverlapPolicy;
use crate::propensity::clip_of;
use crate::scores::{LinearContrast, ScoreColumn, ScoreSummary, ScoreTable};

thread_local! {
    /// Cell models (multinomial propensity or per-cell outcome regression) fitted on this
    /// thread since it started; read only through [`count_cell_model_fits`].
    static CELL_MODEL_FITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn note_cell_model_fit() {
    CELL_MODEL_FITS.with(|fits| fits.set(fits.get().saturating_add(1)));
}

/// Run `work` and return its result with the number of cell models it fitted on the calling
/// thread: one multinomial propensity per fold plus one outcome regression per fold, cell and
/// threshold. This is the cell route's fit instrument; it counts fits that completed, so it
/// is evidence that a refit really happened (or did not).
pub fn count_cell_model_fits<R>(work: impl FnOnce() -> R) -> (R, u64) {
    let before = CELL_MODEL_FITS.with(std::cell::Cell::get);
    let out = work();
    let after = CELL_MODEL_FITS.with(std::cell::Cell::get);
    (out, after.saturating_sub(before))
}

/// Widest joint binary intervention a cell arm code can address: the arm is a `u32` bitmask with
/// one bit per coordinate.
///
/// This is a representation bound only. The estimator fits any `k` whose `2^k` joint cells are
/// all populated by the complete-case rows, and positivity is what limits `k` in practice: every
/// joint cell must appear in every cross-fit training fold with more rows than design columns
/// (an empty or sparse cell is refused with its own error, before any score is formed), and the
/// score and propensity tables are admitted against the workflow's memory account.
pub const MAX_JOINT_BINARY: usize = 31;

/// Named refuse: coarsened `continuous_cell` is not a point CDE.
pub const POINT_CDE_UNSUPPORTED: &str = "point controlled direct effect is unsupported; continuous_cell coarsens D onto a grid and is not do(D=d0)";

/// Cell-saturated joint AIPW estimator.
#[derive(Clone, Debug)]
pub struct CellSaturatedAipw {
    /// Dense backend.
    pub backend: FaerBackend,
    /// Cross-fit folds.
    pub folds: usize,
    /// GLM options retained for estimator configuration.
    pub glm_options: GlmOptions,
    /// Overlap policy (clip applied to each cell propensity before normalize).
    pub overlap: OverlapPolicy,
    /// Seed of the cell-stratified, unit-level fold plan (see
    /// `crossfit_plan::crossfit_fold_plan`); set it to the run's master seed.
    pub fold_seed: u64,
}

impl Default for CellSaturatedAipw {
    fn default() -> Self {
        Self::new()
    }
}

impl CellSaturatedAipw {
    /// Defaults: 5 folds, clip 0.01.
    #[must_use]
    pub fn new() -> Self {
        Self {
            backend: FaerBackend,
            folds: DEFAULT_AIPW_FOLDS,
            glm_options: GlmOptions::default(),
            overlap: OverlapPolicy::RequireDiagnostics { clip: Some(0.01), trim: None },
            fold_seed: 0,
        }
    }

    /// Set the fold-plan seed (the run's master seed, so the reported cross-fit seed governs
    /// the folds).
    #[must_use]
    pub const fn with_fold_seed(mut self, fold_seed: u64) -> Self {
        self.fold_seed = fold_seed;
        self
    }

    /// Fit cell scores for binary treatments `treatments` on `adjustment`.
    ///
    /// A continuous coordinate is refused: coarsening D is not `do(D=d0)`.
    ///
    /// # Errors
    ///
    /// No treatments, more joint cells than complete-case rows, empty cells needed for a requested contrast,
    /// a fold missing a cell that appears in the data, or a continuous cell
    /// (point CDE is unsupported).
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticResponseDag route, which runs this kernel function with the same inputs"
    )]
    pub fn fit_scores(
        &self,
        data: &TabularData,
        spec: &CellScoreSpec<'_>,
    ) -> Result<ScoreTable, EstimationError> {
        self.fit_scores_kernel(data, spec)
    }

    #[doc(hidden)]
    pub fn fit_scores_kernel(
        &self,
        data: &TabularData,
        spec: &CellScoreSpec<'_>,
    ) -> Result<ScoreTable, EstimationError> {
        if spec.treatments.is_empty() {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "cell-saturated AIPW requires at least one binary treatment",
            ));
        }
        self.fit_scores_with_assignment_kernel(data, spec, SharedCellInputs::default())
    }

    /// Fit cell scores using a caller-assigned fold vector and/or `[1 | Z…]` design.
    ///
    /// `fold_ids` and `design` are complete-case aligned with the prepared rows.
    ///
    /// # Errors
    ///
    /// Same refusals as [`Self::fit_scores`], plus assignment shape mismatch.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticResponseDag route, which runs this kernel function with the same inputs"
    )]
    pub fn fit_scores_with_assignment(
        &self,
        data: &TabularData,
        spec: &CellScoreSpec<'_>,
        shared: SharedCellInputs<'_>,
    ) -> Result<ScoreTable, EstimationError> {
        self.fit_scores_with_assignment_kernel(data, spec, shared)
    }

    #[doc(hidden)]
    pub fn fit_scores_with_assignment_kernel(
        &self,
        data: &TabularData,
        spec: &CellScoreSpec<'_>,
        shared: SharedCellInputs<'_>,
    ) -> Result<ScoreTable, EstimationError> {
        if data.storage().weights().is_some() {
            return Err(crate::sampling_weights::unsupported_route(
                "the table carries observation weights, which this unweighted cell-saturated \
                 fit would not read, so the scores would describe the unweighted rows. Next \
                 attempt: fit through the weighted entry point, or drop the weights from the table",
            ));
        }
        self.fit_scores_inner(data, spec, shared, None)
    }

    /// Fit cell scores for the weighted population the table's observation weights declare.
    ///
    /// Zero-weight rows are dropped before any fold or fit (the scores equal those of the
    /// table with the rows deleted), the multinomial propensity maximizes the weighted
    /// likelihood and each cell outcome model is weighted least squares, so a score is the
    /// augmented inverse-probability score of the weighted population. The retained weights
    /// (mean one over the analysed rows, in score-row order) and their record are returned
    /// beside the table; its means and variances are the weighted ones only when summarized
    /// with those weights.
    ///
    /// # Errors
    ///
    /// The refusals of [`Self::fit_scores`], and `sampling_weights_invalid` when the table
    /// carries no weights or none of the analysed rows has positive weight.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticResponseDag route, which runs this kernel function with the same inputs"
    )]
    pub fn fit_scores_sampling_weighted(
        &self,
        data: &TabularData,
        spec: &CellScoreSpec<'_>,
        shared: SharedCellInputs<'_>,
    ) -> Result<(ScoreTable, crate::sampling_weights::RetainedSamplingWeights), EstimationError>
    {
        self.fit_scores_sampling_weighted_kernel(data, spec, shared)
    }

    #[doc(hidden)]
    pub fn fit_scores_sampling_weighted_kernel(
        &self,
        data: &TabularData,
        spec: &CellScoreSpec<'_>,
        shared: SharedCellInputs<'_>,
    ) -> Result<(ScoreTable, crate::sampling_weights::RetainedSamplingWeights), EstimationError>
    {
        let Some(source) = data.storage().weights() else {
            return Err(crate::sampling_weights::invalid(
                "the weighted cell-saturated fit needs observation weights on the table",
            ));
        };
        let declared = crate::sampling_weights::SamplingWeights::new(Arc::<[f64]>::from(source))?;
        self.fit_scores_inner_weighted(data, spec, shared, &declared)
    }

    fn fit_scores_inner_weighted(
        &self,
        data: &TabularData,
        spec: &CellScoreSpec<'_>,
        shared: SharedCellInputs<'_>,
        declared: &crate::sampling_weights::SamplingWeights,
    ) -> Result<(ScoreTable, crate::sampling_weights::RetainedSamplingWeights), EstimationError>
    {
        let (table, retained) = self.fit_scores_core(data, spec, shared, Some(declared))?;
        let retained = retained.ok_or_else(|| {
            crate::sampling_weights::invalid("the weighted fit retained no sampling weights")
        })?;
        Ok((table, retained))
    }

    fn fit_scores_inner(
        &self,
        data: &TabularData,
        spec: &CellScoreSpec<'_>,
        shared: SharedCellInputs<'_>,
        declared: Option<&crate::sampling_weights::SamplingWeights>,
    ) -> Result<ScoreTable, EstimationError> {
        self.fit_scores_core(data, spec, shared, declared).map(|(table, _)| table)
    }

    fn fit_scores_core(
        &self,
        data: &TabularData,
        spec: &CellScoreSpec<'_>,
        shared: SharedCellInputs<'_>,
        declared: Option<&crate::sampling_weights::SamplingWeights>,
    ) -> Result<
        (ScoreTable, Option<crate::sampling_weights::RetainedSamplingWeights>),
        EstimationError,
    > {
        let CellScoreSpec { treatments, outcome, adjustment, functional, continuous } = *spec;
        let SharedCellInputs { fold_ids, design } = shared;
        if treatments.is_empty() {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "cell-saturated AIPW requires at least one binary treatment",
            ));
        }
        if continuous.is_some() {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                POINT_CDE_UNSUPPORTED,
            ));
        }
        let mut prepared =
            prepare_cells(data, treatments, outcome, adjustment, continuous, declared)?;
        if let Some(ids) = fold_ids {
            if ids.len() != prepared.n {
                return Err(EstimationError::data_msg(
                    "shared fold assignment length must match complete-case rows",
                ));
            }
            prepared.fold_assignment = Some(ids.to_vec());
        }
        if let Some(shared) = design {
            if shared.len() != prepared.design.len() {
                return Err(EstimationError::data_msg(
                    "shared covariate design length must match the prepared [1 | Z] matrix",
                ));
            }
            prepared.design = shared.to_vec();
            prepared.shared_design = true;
        }
        let thresholds = if functional.quantile_level().is_some() {
            crate::quantile::empirical_threshold_grid(&prepared.outcome, 19)?
                .into_iter()
                .map(Some)
                .collect()
        } else {
            thresholds_of(functional)
        };
        let table = crossfit_cell_scores(&prepared, &thresholds, self)?;
        Ok((table, prepared.weights))
    }
}

/// What a cell-saturated score fit estimates: the jointly intervened treatments, the
/// outcome and its functional, and the adjustment set.
#[derive(Clone, Copy, Debug)]
pub struct CellScoreSpec<'a> {
    /// Binary treatments intervened on jointly (at least one).
    pub treatments: &'a [VariableId],
    /// Outcome variable.
    pub outcome: VariableId,
    /// Common adjustment set.
    pub adjustment: &'a [VariableId],
    /// Outcome functional the score table is built for.
    pub functional: &'a OutcomeFunctional,
    /// Discretized continuous coordinate; refused as an unsupported point CDE.
    pub continuous: Option<ContinuousCellSpec<'a>>,
}

/// Fold assignment and covariate design shared across a batch, both complete-case aligned
/// with the prepared rows. `None` derives them from the data.
#[derive(Clone, Copy, Debug, Default)]
pub struct SharedCellInputs<'a> {
    /// Caller-assigned fold id per row.
    pub fold_ids: Option<&'a [u32]>,
    /// Shared `[1 | Z…]` design.
    pub design: Option<&'a [f64]>,
}

/// Optional discretized continuous coordinate alongside the binary cells.
#[derive(Clone, Copy, Debug)]
pub struct ContinuousCellSpec<'a> {
    /// Continuous variable.
    pub variable: VariableId,
    /// Declared grid; each observed value is snapped to the nearest point.
    pub grid: &'a [f64],
}

struct PreparedCells {
    n: usize,
    ncols: usize,
    design: Vec<f64>,
    cell: Vec<u32>,
    n_cells: usize,
    outcome: Vec<f64>,
    row_index: Vec<antecedent_data::GlobalId>,
    adjustment_set: Arc<[VariableId]>,
    treatments: Arc<[VariableId]>,
    fold_assignment: Option<Vec<u32>>,
    shared_design: bool,
    preparation: Arc<crate::PreparationSummary>,
    /// Sampling weights of the analysed rows (mean one), when the fit is weighted.
    weights: Option<crate::sampling_weights::RetainedSamplingWeights>,
}

#[allow(
    clippy::too_many_lines,
    reason = "complete-case mask, treatment cell coding, design and row index built in one pass over the same mask"
)]
fn prepare_cells(
    data: &TabularData,
    treatments: &[VariableId],
    outcome: VariableId,
    adjustment: &[VariableId],
    continuous: Option<ContinuousCellSpec<'_>>,
    declared: Option<&crate::sampling_weights::SamplingWeights>,
) -> Result<PreparedCells, EstimationError> {
    let mut ids = Vec::with_capacity(2 + treatments.len() + adjustment.len());
    ids.extend_from_slice(treatments);
    ids.push(outcome);
    ids.extend_from_slice(adjustment);
    if continuous.is_some() {
        return Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("route_not_supported"),
            POINT_CDE_UNSUPPORTED,
        ));
    }
    if let Some(c) = continuous {
        ids.push(c.variable);
    }
    let crate::prepare::AdmittedColumns { data, row_mask: mut mask, receipt } =
        crate::prepare::admit_estimator_columns(data, &ids, crate::prepare::FINITE_TABLE_ONLY)?;
    // Rows of weight zero stand for no population unit: they leave before any cell, fold or
    // fit, so every score equals the one computed on the table with those rows deleted.
    let weights = declared.map(|declared| declared.restrict(&mut mask)).transpose()?;
    // Read-only columns borrow the table when the cohort is one run; the outcome and the
    // design are retained, so each is gathered exactly once into what is kept.
    let t_cols: Vec<std::borrow::Cow<'_, [f64]>> = treatments
        .iter()
        .map(|&id| data.float64_selected(id, &mask).map_err(EstimationError::from))
        .collect::<Result<_, _>>()?;
    let y = data.float64_selected(outcome, &mask).map_err(EstimationError::from)?.into_owned();
    let n = y.len();
    if n == 0 {
        return Err(EstimationError::data_msg("no complete-case rows for cell AIPW"));
    }
    let k = treatments.len();
    // Every joint cell needs rows, so a `2^k` that exceeds the row count is an empty cell
    // before any table is built (and keeps the shifts below in range).
    let mut n_cells = u32::try_from(k)
        .ok()
        .and_then(|k| 1usize.checked_shl(k))
        .filter(|cells| *cells <= n)
        .ok_or_else(|| {
            EstimationError::refused_detail(
                "joint_cell_unsupported",
                antecedent_core::reason_details::cell_aipw::EMPTY_CELL,
                "unsupported cell: empty joint treatment combination",
            )
        })?;
    let mut extra: Option<Vec<usize>> = None;
    if let Some(spec) = continuous {
        if spec.grid.is_empty()
            || spec.grid.iter().any(|v| !v.is_finite())
            || spec.grid.windows(2).any(|p| p[0] >= p[1])
            || treatments.contains(&spec.variable)
            || adjustment.contains(&spec.variable)
            || spec.variable == outcome
        {
            return Err(EstimationError::data_msg(
                "continuous cell grid must be finite, increasing, non-empty and use a distinct coordinate",
            ));
        }
        let d = data.float64_selected(spec.variable, &mask).map_err(EstimationError::from)?;
        let snapped: Vec<usize> = d.iter().map(|&v| nearest_index(spec.grid, v)).collect();
        n_cells = n_cells.saturating_mul(spec.grid.len());
        extra = Some(snapped);
    }
    let mut cell = vec![0u32; n];
    for i in 0..n {
        let mut code = 0u32;
        for (j, col) in t_cols.iter().enumerate() {
            let v = col[i];
            if v.abs() > 1e-12 && (v - 1.0).abs() > 1e-12 {
                return Err(EstimationError::data_msg(
                    "cell-saturated AIPW requires binary 0/1 treatments",
                ));
            }
            if TreatmentArm::is_treated_indicator(v) {
                code |= 1 << j;
            }
        }
        if let Some(snapped) = extra.as_ref() {
            code += u32::try_from(snapped[i] << k).unwrap_or(0);
        }
        cell[i] = code;
    }
    let mut populated = vec![false; n_cells];
    for &code in &cell {
        if let Some(slot) = populated.get_mut(code as usize) {
            *slot = true;
        }
    }
    if populated.iter().any(|seen| !seen) {
        return Err(EstimationError::refused_detail(
            "joint_cell_unsupported",
            antecedent_core::reason_details::cell_aipw::EMPTY_CELL,
            "unsupported cell: empty joint treatment combination",
        ));
    }
    let ncols = 1 + adjustment.len();
    let mut design = vec![0.0; n * ncols];
    design[..n].fill(1.0);
    for (j, &z) in adjustment.iter().enumerate() {
        let base = (1 + j) * n;
        data.float64_selected_into(z, &mask, &mut design[base..base + n])
            .map_err(EstimationError::from)?;
    }
    let mut row_index = Vec::with_capacity(n);
    for (i, &keep) in mask.iter().enumerate() {
        if keep {
            row_index.push(antecedent_data::GlobalId::new(u64::try_from(i).map_err(|_| {
                        EstimationError::data_msg(
                            "address the row by GlobalId and keep ChunkIndex inside one bounded chunk. A u32 backend feature flag is not that attempt",
                        )
                    })?));
        }
    }
    Ok(PreparedCells {
        n,
        ncols,
        design,
        cell,
        n_cells,
        outcome: y,
        row_index,
        adjustment_set: Arc::from(adjustment.to_vec()),
        treatments: treatments
            .iter()
            .copied()
            .chain(continuous.map(|s| s.variable))
            .collect::<Vec<_>>()
            .into(),
        fold_assignment: None,
        shared_design: false,
        preparation: crate::prepare::preparation_summary(&receipt),
        weights,
    })
}

fn nearest_index(grid: &[f64], value: f64) -> usize {
    let mut best = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, &g) in grid.iter().enumerate() {
        let d = (g - value).abs();
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

/// A fold's fitted cell propensities and the gathered validation design.
struct CellFoldNuisance {
    design_valid: Vec<f64>,
    e_valid: Vec<f64>,
    floor: f64,
}

#[allow(
    clippy::too_many_lines,
    reason = "cross-fitting loop over thresholds and folds that fills the shared score and propensity buffers"
)]
fn crossfit_cell_scores(
    prepared: &PreparedCells,
    thresholds: &[Option<f64>],
    est: &CellSaturatedAipw,
) -> Result<ScoreTable, EstimationError> {
    antecedent_core::execution_attempt::run_operation(
        antecedent_core::execution_attempt::Operation::ScoreConstruction,
        || {
            let n = prepared.n;
            let folds = est.folds;
            if folds < 2 || n < folds {
                return Err(EstimationError::data_msg(
                    "cell AIPW cross-fitting requires folds in 2..=n",
                ));
            }
            let n_cells = prepared.n_cells;
            let mut columns = Vec::new();
            for &thr in thresholds {
                for arm in 0..n_cells {
                    columns.push(ScoreColumn {
                        arm: u32::try_from(arm).unwrap_or(u32::MAX),
                        threshold: thr,
                    });
                }
            }
            // The score and propensity tables are `n` rows by one column per cell and
            // threshold: admitted before they are allocated.
            let _tables =
                crate::util::admit_bound_array::<f64>(n, columns.len().saturating_mul(2))?;
            let mut scores = vec![0.0; n * columns.len()];
            let mut propensities = vec![0.0; n * columns.len()];
            let source = match prepared.fold_assignment.as_deref() {
                Some(ids) => FoldSource::Shared(ids),
                None => FoldSource::Stratified {
                    strata: &prepared.cell,
                    units: &prepared.row_index,
                    seed: est.fold_seed,
                },
            };
            let plan = CrossfitPlan::derive(n, folds, source, &SHARED_FOLD_ID_ERRORS)?;
            let clip = clip_of(est.overlap);
            let row_weights: Option<&[f64]> = prepared.weights.as_ref().map(|w| &*w.weights);

            plan.run(
                None,
                |_fold| Ok(()),
                |FoldRows { train, valid, .. }| {
                    let design_train = rows_colmajor(&prepared.design, n, prepared.ncols, train);
                    let design_valid = rows_colmajor(&prepared.design, n, prepared.ncols, valid);

                    let mut seen_cells = vec![false; n_cells];
                    for &i in train {
                        let cell = prepared.cell[i] as usize;
                        if let Some(slot) = seen_cells.get_mut(cell) {
                            *slot = true;
                        }
                    }
                    if seen_cells.iter().any(|seen| !seen) {
                        return Err(EstimationError::unsupported_coded(antecedent_core::reason_code!("positivity_violated"), 
                            "unsupported cell: cross-fit training fold is missing a joint treatment combination",
                        ));
                    }
                    let train_cells: Vec<_> =
                        train.iter().map(|&i| prepared.cell[i] as usize).collect();
                    let train_weights: Option<Vec<f64>> =
                        row_weights.map(|w| train.iter().map(|&i| w[i]).collect());
                    let e_valid = multinomial_propensity(
                        DesignRows { values: &design_train, rows: train.len() },
                        &train_cells,
                        train_weights.as_deref(),
                        DesignRows { values: &design_valid, rows: valid.len() },
                        prepared.ncols,
                        n_cells,
                        est.backend,
                    )?;
                    note_cell_model_fit();
                    // The clip is the only floor. With none, a cell propensity of exactly 0
                    // (infinite weight) is refused rather than silently floored at a hidden
                    // constant.
                    let floor = clip.unwrap_or(0.0);
                    if clip.is_none() && e_valid.iter().any(|&e| e.is_nan() || e <= 0.0) {
                        return Err(EstimationError::OverlapWithFields {
                            message: "a fitted cell propensity is 0 (or not finite) and no clip is set; the inverse-probability weight is infinite — set an overlap clip",
                            fields: Box::new(crate::overlap::propensity_score_fields(&e_valid)),
                        });
                    }
                    Ok(CellFoldNuisance { design_valid, e_valid, floor })
                },
                |FoldRows { train, valid, .. }, nuisance| {
                    let CellFoldNuisance { design_valid, e_valid, floor } = nuisance;
                    // Outcome at row `i` under a threshold: the outcome itself, or its indicator
                    // of exceeding the threshold.
                    let outcome_at = |threshold: Option<f64>, i: usize| match threshold {
                        None => prepared.outcome[i],
                        Some(c) => f64::from(prepared.outcome[i] > c),
                    };
                    if thresholds.is_empty() {
                        return Ok(());
                    }
                    for c in 0..n_cells {
                        // A cell's training rows, design and weight roots do not depend on the
                        // threshold: the design is factored once, on its first threshold, and
                        // every later threshold replaces only the right-hand side. One cell's
                        // factor is alive at a time.
                        let cell_train: Vec<usize> = train
                            .iter()
                            .copied()
                            .filter(|&i| prepared.cell[i] as usize == c)
                            .collect();
                        // The per-cell OLS needs residual degrees of freedom: a cell with no
                        // more training rows than design columns is an exact interpolant (or
                        // underdetermined), and swapping in a cell mean would silently leave
                        // double robustness resting on the propensity alone. Refuse instead.
                        if cell_train.len() <= prepared.ncols {
                            return Err(EstimationError::unsupported(
                                "sparse cell: a cross-fit training cell has no more rows than design columns, so its outcome model has no residual degrees of freedom",
                            ));
                        }
                        let mut design_c =
                            rows_colmajor(&prepared.design, n, prepared.ncols, &cell_train);
                        let root: Option<Vec<f64>> =
                            row_weights.map(|w| cell_train.iter().map(|&i| w[i].sqrt()).collect());
                        if let Some(root) = &root {
                            // Weighted least squares: every row of the design and the
                            // outcome scaled by the root of its weight.
                            for column in design_c.chunks_exact_mut(cell_train.len()) {
                                for (value, scale) in column.iter_mut().zip(root) {
                                    *value *= scale;
                                }
                            }
                        }
                        let mut cell_fit = est.backend.shared_design_least_squares(
                            &design_c,
                            cell_train.len(),
                            prepared.ncols,
                        );
                        for (t_idx, &threshold) in thresholds.iter().enumerate() {
                            for (k, &i) in valid.iter().enumerate() {
                                propensities[(t_idx * n_cells + c) * n + i] =
                                    e_valid[c * valid.len() + k];
                            }
                            let mut y_c: Vec<f64> =
                                cell_train.iter().map(|&i| outcome_at(threshold, i)).collect();
                            if let Some(root) = &root {
                                for (value, scale) in y_c.iter_mut().zip(root) {
                                    *value *= scale;
                                }
                            }
                            let coefficients = cell_fit
                                .coefficients(&y_c)
                                .map_err(crate::error::EstimationError::from)?;
                            note_cell_model_fit();
                            let mut pred = Vec::new();
                            predict_colmajor(
                                &design_valid,
                                valid.len(),
                                prepared.ncols,
                                &coefficients,
                                &mut pred,
                            );
                            let col = t_idx * n_cells + c;
                            for (k, &i) in valid.iter().enumerate() {
                                let a = f64::from(prepared.cell[i] as usize == c);
                                let e = e_valid[c * valid.len() + k].max(floor);
                                scores[col * n + i] =
                                    pred[k] + (a / e) * (outcome_at(threshold, i) - pred[k]);
                            }
                        }
                    }
                    Ok(())
                },
            )?;

            Ok(ScoreTable {
                observed_arm: prepared.cell.clone().into(),
                propensities: propensities.into(),
                observed_outcome: prepared.outcome.clone().into(),
                n_rows: n,
                row_index: Arc::from(prepared.row_index.clone()),
                fold_ids: Arc::from(plan.into_fold_ids()),
                n_folds: u32::try_from(folds).unwrap_or(u32::MAX),
                scores: Arc::from(scores),
                columns: Arc::from(columns),
                adjustment_set: Arc::clone(&prepared.adjustment_set),
                nuisance_provenance: Arc::from(
                    match (
                        prepared.fold_assignment.is_some() || prepared.shared_design,
                        prepared.weights.is_some(),
                    ) {
                        (true, false) => {
                            "cell.aipw.crossfit.multinomial_logit.ols.v1;batch.shared_design"
                        }
                        (false, false) => "cell.aipw.crossfit.multinomial_logit.ols.v1",
                        (true, true) => {
                            "cell.aipw.crossfit.multinomial_logit.ols.v1;batch.shared_design;sampling_weights"
                        }
                        (false, true) => {
                            "cell.aipw.crossfit.multinomial_logit.ols.v1;sampling_weights"
                        }
                    },
                ),
                propensity_clip: clip,
                treatment: prepared.treatments[0],
                intervened: Arc::clone(&prepared.treatments),
                preparation: Some(Arc::clone(&prepared.preparation)),
            })
        },
    )
}

fn multinomial_workspace_cells(n: usize, nv: usize, p: usize, k: usize) -> Option<usize> {
    let d = k.checked_sub(1)?.checked_mul(p)?;
    n.checked_mul(2)?
        .checked_add(nv)?
        .checked_mul(k)?
        .checked_add(d.checked_mul(d)?.checked_mul(2)?)?
        .checked_add(d.checked_mul(8)?)
}

fn multinomial_poll() -> Result<(), EstimationError> {
    if antecedent_core::numerical_admission::is_cancelled() {
        return Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("cancelled_no_claim"),
            "cell AIPW multinomial fit was cancelled",
        ));
    }
    Ok(())
}

// Reference-cell multinomial likelihood with Newton steps and backtracking.
// A tiny diagonal numerical stabilization is used only in the Newton solve;
// acceptance and convergence use the unpenalized likelihood/score.
/// Column-major rows of a cell-propensity design.
#[derive(Clone, Copy)]
struct DesignRows<'a> {
    values: &'a [f64],
    rows: usize,
}

#[allow(
    clippy::too_many_lines,
    reason = "one multinomial fit-and-predict over the shared train and validation design rows"
)]
#[allow(clippy::verbose_bit_mask, reason = "the mask controls a bounded periodic check")]
fn multinomial_propensity(
    train: DesignRows<'_>,
    cells: &[usize],
    row_weights: Option<&[f64]>,
    valid: DesignRows<'_>,
    p: usize,
    k: usize,
    backend: FaerBackend,
) -> Result<Vec<f64>, EstimationError> {
    let DesignRows { values: train, rows: n } = train;
    let DesignRows { values: valid, rows: nv } = valid;
    antecedent_core::execution_attempt::run_operation(
        antecedent_core::execution_attempt::Operation::GlmFit,
        || {
            let workspace_cells = multinomial_workspace_cells(n, nv, p, k).ok_or(
                EstimationError::Admission(antecedent_core::execution::AdmissionError::Overflow),
            )?;
            multinomial_poll()?;
            let _parent_lease = crate::util::admit_bound_array::<f64>(workspace_cells, 1)?;
            let d = (k - 1) * p;
            let mut beta = vec![0.0; d];
            let probabilities =
                |x: &[f64], rows: usize, b: &[f64]| -> Result<Vec<f64>, EstimationError> {
                    let mut out = vec![0.0; rows * k];
                    let mut work = 0usize;
                    for r in 0..rows {
                        if r % 64 == 0 {
                            multinomial_poll()?;
                        }
                        let mut max_eta: f64 = 0.0;
                        for c in 0..k - 1 {
                            let mut eta = 0.0;
                            for j in 0..p {
                                if work & 1023 == 0 {
                                    multinomial_poll()?;
                                }
                                work = work.wrapping_add(1);
                                eta += x[j * rows + r] * b[c * p + j];
                            }
                            out[c * rows + r] = eta;
                            max_eta = max_eta.max(eta);
                        }
                        let mut mass = (-max_eta).exp();
                        out[(k - 1) * rows + r] = mass;
                        for c in 0..k - 1 {
                            out[c * rows + r] = (out[c * rows + r] - max_eta).exp();
                            mass += out[c * rows + r];
                        }
                        for c in 0..k {
                            out[c * rows + r] /= mass;
                        }
                    }
                    Ok(out)
                };
            // Weighted likelihood: `row_weight(r)` is the sampling weight of training row `r`
            // (one when unweighted), and the objective is the weighted mean.
            let row_weight = |r: usize| row_weights.map_or(1.0, |w| w[r]);
            let weight_total: f64 = (0..n).map(row_weight).sum();
            let loss = |prob: &[f64]| -> f64 {
                cells
                    .iter()
                    .enumerate()
                    .map(|(r, &c)| -row_weight(r) * prob[c * n + r].max(f64::MIN_POSITIVE).ln())
                    .sum::<f64>()
                    / weight_total
            };
            let score = |prob: &[f64]| -> Result<Vec<f64>, EstimationError> {
                let mut gradient = vec![0.0; d];
                let mut work = 0usize;
                for r in 0..n {
                    for c in 0..k - 1 {
                        for j in 0..p {
                            if work & 1023 == 0 {
                                multinomial_poll()?;
                            }
                            work = work.wrapping_add(1);
                            gradient[c * p + j] += row_weight(r)
                                * train[j * n + r]
                                * (prob[c * n + r] - f64::from(cells[r] == c))
                                / weight_total;
                        }
                    }
                }
                Ok(gradient)
            };
            let mut ws = antecedent_stats::LeastSquaresWorkspace::default();
            let mut products = vec![0.0; p * p];
            for iteration in 0..100 {
                multinomial_poll()?;
                let prob = probabilities(train, n, &beta)?;
                let gradient = score(&prob)?;
                let mut hessian = vec![0.0; d * d];
                let mut work = 0usize;
                for r in 0..n {
                    if r % 64 == 0 {
                        multinomial_poll()?;
                    }
                    // The row's weighted design products `w·x_j·x_l` are shared by every
                    // `(c, e)` block, so they are formed once per row. The product rounds in
                    // the same order as the full expression, so the Hessian is unchanged.
                    for j in 0..p {
                        for l in 0..p {
                            products[j * p + l] =
                                row_weight(r) * train[j * n + r] * train[l * n + r];
                        }
                    }
                    for c in 0..k - 1 {
                        for j in 0..p {
                            let a = c * p + j;
                            for e in 0..k - 1 {
                                for l in 0..p {
                                    if work & 1023 == 0 {
                                        multinomial_poll()?;
                                    }
                                    work = work.wrapping_add(1);
                                    let b = e * p + l;
                                    hessian[b * d + a] += products[j * p + l]
                                        * prob[c * n + r]
                                        * (f64::from(c == e) - prob[e * n + r])
                                        / weight_total;
                                }
                            }
                        }
                    }
                }
                if gradient.iter().all(|v| v.abs() < 1e-8) {
                    return probabilities(valid, nv, &beta);
                }
                for j in 0..d {
                    hessian[j * d + j] += 1e-10;
                }
                let step = backend
                    .least_squares(&hessian, d, d, &gradient, &mut ws)
                    .map_err(crate::error::EstimationError::from)?
                    .coefficients;
                let old = loss(&prob);
                let mut scale = 1.0;
                let mut accepted = false;
                for _ in 0..30 {
                    let trial: Vec<_> =
                        beta.iter().zip(&step).map(|(b, s)| b - scale * s).collect();
                    let trial_prob = probabilities(train, n, &trial)?;
                    if loss(&trial_prob) < old {
                        beta = trial;
                        accepted = true;
                        break;
                    }
                    // At the optimum, a summed loss cannot reliably resolve the
                    // final Newton decrease (O(score²)). Certify that trial using
                    // the SAME unpenalized score tolerance as the iteration entry;
                    // never accept mere loss equality or a small parameter step.
                    if score(&trial_prob)?.iter().all(|v| v.abs() < 1e-8) {
                        return probabilities(valid, nv, &trial);
                    }
                    scale *= 0.5;
                }
                if !accepted {
                    return Err(EstimationError::data_msg(format!(
                        "multinomial propensity failed to converge: iteration={iteration}, loss={old:.17e}, max_score={:.17e}, newton_decrement={:.17e}",
                        gradient.iter().map(|v| v.abs()).fold(0.0_f64, f64::max),
                        gradient.iter().zip(&step).map(|(g, s)| g * s).sum::<f64>(),
                    )));
                }
            }
            Err(EstimationError::data_msg("multinomial propensity exceeded iteration limit"))
        },
    )
}

/// Highest-order interaction contrast of a mean-functional table over `k >= 2` binary factors:
/// `(μ_11 − μ_10) − (μ_01 − μ_00)` for two factors, the three-way difference of differences for
/// three, and so on (see [`interaction_coefficients`]).
///
/// # Errors
///
/// A grid of thresholds, or a mean-column count that is not `2^k` with `k >= 2`.
pub fn interaction_contrast(table: &ScoreTable) -> Result<LinearContrast, EstimationError> {
    let summary = table.summarize(None)?;
    contrast_for(table, &summary, &CellContrastSpec::Interaction)
}

/// Requested-cell minus all-zero control, with score-difference influence.
///
/// # Errors
///
/// Missing cells, an exceedance grid, or a contrast that cannot be formed.
pub fn cell_minus_control_contrast(
    table: &ScoreTable,
    requested_arm: u32,
) -> Result<(LinearContrast, Vec<f64>), EstimationError> {
    family_contrast_for(table, requested_arm, &CellContrastSpec::CellMinusControl)
}

/// The contrast a cell table is asked for, parsed once from its text form.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum CellContrastSpec {
    /// Highest-order interaction of a `2^k` cell table.
    Interaction,
    /// Requested cell minus the all-zero control (needs a requested arm).
    CellMinusControl,
    /// Raw coefficients, one per mean column.
    Coefficients(Vec<f64>),
}

impl CellContrastSpec {
    /// Parse `interaction`, `cell_minus_control` or a comma-separated coefficient list.
    ///
    /// # Errors
    ///
    /// Any other text.
    pub fn parse(spec: &str) -> Result<Self, EstimationError> {
        match spec {
            "interaction" => Ok(Self::Interaction),
            "cell_minus_control" => Ok(Self::CellMinusControl),
            other => parse_coefficients(other)
                .map(Self::Coefficients)
                .ok_or_else(|| EstimationError::unsupported("unknown cell contrast")),
        }
    }
}

/// Named cell contrast and its per-row score-difference influence.
///
/// `cell_minus_control` is requested cell minus arm 0. `interaction` is the highest-order
/// interaction of a `2^k` table (`+μ00 −μ10 −μ01 +μ11` on a 2×2 table).
///
/// # Errors
///
/// Unknown name, a grid, or an unsupported cell.
pub fn family_cell_contrast(
    table: &ScoreTable,
    requested_arm: u32,
    spec: &str,
) -> Result<(LinearContrast, Vec<f64>), EstimationError> {
    let summary = table.summarize(None)?;
    let spec = CellContrastSpec::parse(spec)?;
    family_contrast_with_summary(table, &summary, requested_arm, &spec)
}

fn family_contrast_for(
    table: &ScoreTable,
    requested_arm: u32,
    spec: &CellContrastSpec,
) -> Result<(LinearContrast, Vec<f64>), EstimationError> {
    let summary = table.summarize(None)?;
    family_contrast_with_summary(table, &summary, requested_arm, spec)
}

fn family_contrast_with_summary(
    table: &ScoreTable,
    summary: &ScoreSummary,
    requested_arm: u32,
    spec: &CellContrastSpec,
) -> Result<(LinearContrast, Vec<f64>), EstimationError> {
    let coeffs = match spec {
        CellContrastSpec::CellMinusControl => {
            cell_minus_control_coefficients(table, requested_arm)?
        }
        CellContrastSpec::Interaction => {
            let coeffs = interaction_coefficients(table)?;
            let first = table.columns.first().and_then(|c| c.threshold);
            let n_mean = table.columns.iter().filter(|c| c.threshold == first).count();
            if n_mean < 4 || !n_mean.is_power_of_two() {
                return Err(EstimationError::unsupported_coded(
                    antecedent_core::reason_code!("route_not_supported"),
                    "family interaction contrast requires a 2^k cell table with k >= 2 factors",
                ));
            }
            coeffs
        }
        CellContrastSpec::Coefficients(_) => {
            return Err(EstimationError::unsupported("unknown cell contrast"));
        }
    };
    let contrast = table.linear_contrast(summary, &coeffs)?;
    let scores = table.combine_scores(&coeffs)?;
    Ok((contrast, scores))
}

/// Coefficients for requested cell minus the all-zero control on the first
/// threshold slice.
///
/// # Errors
///
/// Missing cells or an exceedance grid.
pub fn cell_minus_control_coefficients(
    table: &ScoreTable,
    requested_arm: u32,
) -> Result<Vec<f64>, EstimationError> {
    if table.distinct_threshold_count() > 1 {
        return Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("route_not_supported"),
            "cell_minus_control on an exceedance grid is not supported; request a single threshold",
        ));
    }
    let first = table.columns.first().and_then(|c| c.threshold);
    let req = table
        .columns
        .iter()
        .position(|c| c.arm == requested_arm && c.threshold == first)
        .ok_or(EstimationError::unsupported("unsupported requested cell"))?;
    let ctl = table
        .columns
        .iter()
        .position(|c| c.arm == 0 && c.threshold == first)
        .ok_or(EstimationError::unsupported("control cell is missing"))?;
    let mut coeffs = vec![0.0; table.n_columns()];
    if req != ctl {
        coeffs[ctl] = -1.0;
        coeffs[req] = 1.0;
    }
    Ok(coeffs)
}

/// Coefficients of the highest-order interaction of the `k` binary factors of a `2^k` cell table
/// (`k >= 2`), on the first threshold slice: the cell with arm code `a` carries
/// `(-1)^(k - popcount(a))`. On a 2×2 table this is `+μ00 −μ10 −μ01 +μ11`; on a 2×2×2 table
/// it is the three-way difference of differences of differences.
///
/// # Errors
///
/// An exceedance grid, or a mean-column count that is not `2^k` with `k >= 2`.
pub fn interaction_coefficients(table: &ScoreTable) -> Result<Vec<f64>, EstimationError> {
    if table.distinct_threshold_count() > 1 {
        return Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("route_not_supported"),
            "interaction contrast on an exceedance grid is not supported; request a single Exceedance threshold or a raw coefficient vector",
        ));
    }
    let first_threshold = table.columns.first().and_then(|c| c.threshold);
    let mean_cols: Vec<usize> = table
        .columns
        .iter()
        .enumerate()
        .filter(|(_, c)| c.threshold == first_threshold)
        .map(|(i, _)| i)
        .collect();
    if mean_cols.len() < 4 || !mean_cols.len().is_power_of_two() {
        return Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("route_not_supported"),
            "interaction contrast requires a 2^k cell table with k >= 2 factors",
        ));
    }
    let factors = mean_cols.len().trailing_zeros();
    let mut coeffs = vec![0.0; table.n_columns()];
    for &column in &mean_cols {
        let arm = table.columns[column].arm;
        if arm as usize >= mean_cols.len() {
            return Err(EstimationError::unsupported(
                "interaction contrast requires arm codes 0..2^k on the mean cells",
            ));
        }
        coeffs[column] = if (factors - arm.count_ones()).is_multiple_of(2) { 1.0 } else { -1.0 };
    }
    Ok(coeffs)
}

/// Named or raw linear cell contrast.
///
/// `interaction` is the highest-order interaction on cells in ascending arm-code order
/// (`00,01,10,11` on a 2×2 table).
/// A raw contrast is `c0,c1,...` coefficients matching the mean columns.
///
/// # Errors
///
/// Unknown name or unsupported cell.
pub fn contrast_named(table: &ScoreTable, spec: &str) -> Result<LinearContrast, EstimationError> {
    let summary = table.summarize(None)?;
    contrast_from_summary(table, &summary, spec)
}

fn contrast_for(
    table: &ScoreTable,
    summary: &ScoreSummary,
    spec: &CellContrastSpec,
) -> Result<LinearContrast, EstimationError> {
    let coeffs = match spec {
        CellContrastSpec::Interaction => interaction_coefficients(table)?,
        CellContrastSpec::CellMinusControl => {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("required_option_missing"),
                "cell_minus_control requires a requested arm; use family_cell_contrast",
            ));
        }
        CellContrastSpec::Coefficients(raw) => {
            if raw.len() != table.n_columns() {
                return Err(EstimationError::data_msg("contrast length must match score columns"));
            }
            raw.clone()
        }
    };
    table.linear_contrast(summary, &coeffs)
}

/// Evaluate a named contrast against a supplied (possibly weighted) summary.
pub(crate) fn contrast_from_summary(
    table: &ScoreTable,
    summary: &ScoreSummary,
    spec: &str,
) -> Result<LinearContrast, EstimationError> {
    contrast_for(table, summary, &CellContrastSpec::parse(spec)?)
}

/// Joint IF summary plus a named contrast.
///
/// # Errors
///
/// Contrast failure.
pub fn summarize_with_contrast(
    table: &ScoreTable,
    spec: &str,
    weights: Option<&[f64]>,
) -> Result<(ScoreSummary, LinearContrast), EstimationError> {
    let summary = table.summarize(weights)?;
    let contrast = contrast_from_summary(table, &summary, spec)?;
    Ok((summary, contrast))
}

fn parse_coefficients(spec: &str) -> Option<Vec<f64>> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        out.push(part.trim().parse().ok()?);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use antecedent_core::StreamDomain;

    use super::*;
    use antecedent_core::{
        CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    };
    use antecedent_data::{Float64Column, OwnedColumn, OwnedColumnarStorage, ValidityBitmap};
    use antecedent_kernels::standard_normal;

    #[test]
    fn multinomial_scratch_preflight_and_inherited_cancellation() {
        use antecedent_core::execution::AdmissionPool;
        assert!(multinomial_workspace_cells(usize::MAX, 1, 1, 2).is_none());
        let call = || {
            multinomial_propensity(
                DesignRows { values: &[1.0, 1.0], rows: 2 },
                &[0, 1],
                None,
                DesignRows { values: &[1.0], rows: 1 },
                1,
                2,
                FaerBackend,
            )
        };
        let low = ExecutionContext::for_tests(4).with_admission(AdmissionPool::fixed(1, 1));
        assert!(antecedent_core::numerical_admission::with_context(&low, call).is_err());
        let cancelled = ExecutionContext::for_tests(4);
        cancelled.cancellation.cancel();
        let error =
            antecedent_core::numerical_admission::with_context(&cancelled, call).unwrap_err();
        assert_eq!(error.reason_code(), Some("cancelled_no_claim"));
    }

    #[test]
    fn multinomial_propensity_matches_exact_two_stratum_frequencies() {
        // With [1,Z] and Z in {-1,+1}, each reference-cell log odds is
        // independently parameterized in both strata. Its MLE is the observed
        // cell frequency: no production Newton or softmax function is reused.
        for counts in
            [[[77usize, 93, 81, 96], [95, 91, 96, 99]], [[1, 20, 200, 100], [3, 7, 11, 19]]]
        {
            let n: usize = counts.iter().flatten().sum();
            let mut train = vec![1.0; n];
            let mut cells = Vec::with_capacity(n);
            for (stratum, row) in counts.iter().enumerate() {
                for (cell, &count) in row.iter().enumerate() {
                    for _ in 0..count {
                        train.push(if stratum == 0 { -1.0 } else { 1.0 });
                        cells.push(cell);
                    }
                }
            }
            let probabilities = super::multinomial_propensity(
                super::DesignRows { values: &train, rows: n },
                &cells,
                None,
                super::DesignRows { values: &[1.0, 1.0, -1.0, 1.0], rows: 2 },
                2,
                4,
                FaerBackend,
            )
            .unwrap();
            for stratum in 0..2 {
                let total = counts[stratum].iter().sum::<usize>() as f64;
                for cell in 0..4 {
                    let expected = counts[stratum][cell] as f64 / total;
                    assert!((probabilities[cell * 2 + stratum] - expected).abs() < 1e-7);
                }
                assert!(
                    ((0..4).map(|cell| probabilities[cell * 2 + stratum]).sum::<f64>() - 1.0).abs()
                        < 1e-14
                );
            }
        }
    }

    fn interaction_dgp(n: usize) -> TabularData {
        let mut rng = ExecutionContext::for_tests(9).rng.stream_for(StreamDomain::Estimate, 0xC11);
        let mut a = vec![0.0; n];
        let mut d = vec![0.0; n];
        let mut z = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            let zi = standard_normal(&mut rng);
            z[i] = zi;
            a[i] = f64::from(rng.next_f64() < 0.5);
            d[i] = f64::from(rng.next_f64() < 0.5);
            y[i] = 1.5 * a[i] * d[i] + 0.2 * zi + 0.25 * standard_normal(&mut rng);
        }
        table_from(a, d, y, z)
    }

    fn table_from(a: Vec<f64>, d: Vec<f64>, y: Vec<f64>, z: Vec<f64>) -> TabularData {
        let n = a.len();
        let mut b = CausalSchemaBuilder::new();
        for (name, hint) in [
            ("a", RoleHint::TreatmentCandidate),
            ("d", RoleHint::TreatmentCandidate),
            ("y", RoleHint::OutcomeCandidate),
            ("z", RoleHint::Context),
        ] {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let cols = [a, d, y, z]
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                OwnedColumn::Float64(
                    Float64Column::new(
                        VariableId::from_raw(i as u32),
                        Arc::from(v),
                        ValidityBitmap::all_valid(n),
                    )
                    .unwrap(),
                )
            })
            .collect();
        TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap())
    }

    #[test]
    fn weighted_contrast_uses_target_summary_and_exceedance_cells() {
        let data = interaction_dgp(1000);
        let table = CellSaturatedAipw::new()
            .fit_scores_kernel(
                &data,
                &CellScoreSpec {
                    treatments: &[VariableId::from_raw(0), VariableId::from_raw(1)],
                    outcome: VariableId::from_raw(2),
                    adjustment: &[VariableId::from_raw(3)],
                    functional: &OutcomeFunctional::exceedance(0.5),
                    continuous: None,
                },
            )
            .unwrap();
        let weights: Vec<_> =
            (0..table.n_rows).map(|i| if i % 3 == 0 { 4.0 } else { 1.0 }).collect();
        let (summary, contrast) =
            summarize_with_contrast(&table, "interaction", Some(&weights)).unwrap();
        let expected = table.linear_contrast(&summary, &[1.0, -1.0, -1.0, 1.0]).unwrap();
        assert_eq!(contrast, expected);
    }

    #[test]
    fn missing_training_cell_refuses_instead_of_fabricating_scores() {
        // Cell 1 has only rows 0 and 5. The seeded stratified fold plan
        // (`crossfit_fold_plan`) spreads a cell's rows across folds where it can,
        // so leaving `fold_assignment` unset would (now) hold out at most one of
        // the two rows per fold and hit the *sparse*-cell refusal instead (covered
        // separately by `sparse_training_cell_refuses_instead_of_swapping_in_a_cell_mean`).
        // An explicit assignment that puts both cell-1 rows in fold 0's validation
        // set forces the fold to train with cell 1 entirely absent, which is what
        // this test means to exercise.
        let prepared = PreparedCells {
            n: 10,
            ncols: 1,
            design: vec![1.0; 10],
            cell: vec![1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            n_cells: 2,
            outcome: vec![1.0; 10],
            row_index: (0..10u64).map(antecedent_data::GlobalId::new).collect(),
            adjustment_set: Arc::from([]),
            treatments: Arc::from([VariableId::from_raw(0)]),
            fold_assignment: Some(vec![0, 1, 1, 1, 1, 0, 1, 1, 1, 1]),
            shared_design: false,
            preparation: Arc::new(crate::PreparationSummary::from_parts(
                "in_memory".into(),
                "rows_only".into(),
                Some(10),
                "00".into(),
            )),
            weights: None,
        };
        let err = crossfit_cell_scores(&prepared, &[None], &CellSaturatedAipw::new()).unwrap_err();
        assert!(err.to_string().contains("training fold"));
    }

    #[test]
    fn score_table_records_the_preparation_receipt() {
        let data = interaction_dgp(400);
        let table = CellSaturatedAipw::new()
            .fit_scores_kernel(
                &data,
                &CellScoreSpec {
                    treatments: &[VariableId::from_raw(0), VariableId::from_raw(1)],
                    outcome: VariableId::from_raw(2),
                    adjustment: &[VariableId::from_raw(3)],
                    functional: &OutcomeFunctional::Mean,
                    continuous: None,
                },
            )
            .unwrap();
        let receipt = table.preparation.as_ref().expect("the table carries the receipt");
        assert_eq!(receipt.backend, "direct_arrow");
        assert_eq!(receipt.rows_admitted, Some(table.n_rows as u64));
    }

    #[test]
    fn pure_interaction_recovers_truth() {
        let data = interaction_dgp(2_000);
        let est = CellSaturatedAipw::new();
        let table = est
            .fit_scores_kernel(
                &data,
                &CellScoreSpec {
                    treatments: &[VariableId::from_raw(0), VariableId::from_raw(1)],
                    outcome: VariableId::from_raw(2),
                    adjustment: &[VariableId::from_raw(3)],
                    functional: &OutcomeFunctional::Mean,
                    continuous: None,
                },
            )
            .unwrap();
        let contrast = interaction_contrast(&table).unwrap();
        assert!(
            (contrast.value - 1.5).abs() < 0.35,
            "interaction={} se={}",
            contrast.value,
            contrast.se
        );
        assert!(contrast.se > 0.0);
    }

    #[test]
    fn three_factor_interaction_recovers_the_three_way_term() {
        let n = 4_000;
        let mut rng = ExecutionContext::for_tests(9).rng.stream_for(StreamDomain::Estimate, 0xC12);
        let mut cols: Vec<Vec<f64>> = (0..5).map(|_| Vec::with_capacity(n)).collect();
        for _ in 0..n {
            let zi = standard_normal(&mut rng);
            let a = f64::from(rng.next_f64() < 0.5);
            let b = f64::from(rng.next_f64() < 0.5);
            let c = f64::from(rng.next_f64() < 0.5);
            let y = 2.0 * a * b * c + a * b + 0.2 * zi + 0.25 * standard_normal(&mut rng);
            for (col, v) in cols.iter_mut().zip([a, b, c, y, zi]) {
                col.push(v);
            }
        }
        let mut builder = CausalSchemaBuilder::new();
        for (name, hint) in [
            ("a", RoleHint::TreatmentCandidate),
            ("b", RoleHint::TreatmentCandidate),
            ("c", RoleHint::TreatmentCandidate),
            ("y", RoleHint::OutcomeCandidate),
            ("z", RoleHint::Context),
        ] {
            builder
                .add_variable(
                    name,
                    ValueType::Continuous,
                    SmallRoleSet::from_hint(hint),
                    None,
                    None,
                    MeasurementSpec::default(),
                )
                .unwrap();
        }
        let schema = builder.build().unwrap();
        let columns = cols
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                OwnedColumn::Float64(
                    Float64Column::new(
                        VariableId::from_raw(i as u32),
                        Arc::from(v),
                        ValidityBitmap::all_valid(n),
                    )
                    .unwrap(),
                )
            })
            .collect();
        let data =
            TabularData::new(OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap());
        let table = CellSaturatedAipw::new()
            .fit_scores_kernel(
                &data,
                &CellScoreSpec {
                    treatments: &[
                        VariableId::from_raw(0),
                        VariableId::from_raw(1),
                        VariableId::from_raw(2),
                    ],
                    outcome: VariableId::from_raw(3),
                    adjustment: &[VariableId::from_raw(4)],
                    functional: &OutcomeFunctional::Mean,
                    continuous: None,
                },
            )
            .unwrap();
        let coefficients = interaction_coefficients(&table).unwrap();
        let signs: Vec<f64> = (0..8_u32)
            .map(|arm| if (3 - arm.count_ones()) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        assert_eq!(coefficients, signs);
        let contrast = interaction_contrast(&table).unwrap();
        assert!(
            (contrast.value - 2.0).abs() < 0.5,
            "three-way={} se={}",
            contrast.value,
            contrast.se
        );
        let (family, _) = family_cell_contrast(&table, 7, "interaction").unwrap();
        assert_eq!(family.value.to_bits(), contrast.value.to_bits());
    }

    #[test]
    fn continuous_cell_refuses_point_cde() {
        let data = interaction_dgp(80);
        let err = CellSaturatedAipw::new()
            .fit_scores_kernel(
                &data,
                &CellScoreSpec {
                    treatments: &[VariableId::from_raw(0)],
                    outcome: VariableId::from_raw(2),
                    adjustment: &[VariableId::from_raw(3)],
                    functional: &OutcomeFunctional::Mean,
                    continuous: Some(ContinuousCellSpec {
                        variable: VariableId::from_raw(1),
                        grid: &[0.0, 1.0],
                    }),
                },
            )
            .unwrap_err();
        assert!(err.to_string().contains("do(D=d0)"), "{err}");
    }

    #[test]
    fn unsupported_cell_refuses() {
        let data = interaction_dgp(200);
        let est = CellSaturatedAipw::new();
        let table = est
            .fit_scores_kernel(
                &data,
                &CellScoreSpec {
                    treatments: &[VariableId::from_raw(0), VariableId::from_raw(1)],
                    outcome: VariableId::from_raw(2),
                    adjustment: &[VariableId::from_raw(3)],
                    functional: &OutcomeFunctional::Mean,
                    continuous: None,
                },
            )
            .unwrap();
        let err = contrast_named(&table, "not-a-contrast").unwrap_err();
        assert!(err.to_string().contains("unknown cell contrast"));
    }

    #[test]
    fn sparse_training_cell_refuses_instead_of_swapping_in_a_cell_mean() {
        // Cell (1,1) has exactly three rows; every training fold holds two of them, which is
        // no more than the two design columns [1 | z], so its outcome model has no residual
        // degrees of freedom.
        let n = 60usize;
        let mut a = vec![0.0; n];
        let mut d = vec![0.0; n];
        let z: Vec<f64> = (0..n).map(|i| ((i * 7) % 13) as f64 / 13.0).collect();
        let y: Vec<f64> = (0..n).map(|i| 1.0 + z[i] + 0.1 * ((i % 5) as f64)).collect();
        for i in 0..n {
            match i % 3 {
                0 => {}
                1 => a[i] = 1.0,
                _ => d[i] = 1.0,
            }
        }
        for i in [0usize, 3, 6] {
            a[i] = 1.0;
            d[i] = 1.0;
        }
        let data = table_from(a, d, y, z);
        let err = CellSaturatedAipw::new()
            .fit_scores_kernel(
                &data,
                &CellScoreSpec {
                    treatments: &[VariableId::from_raw(0), VariableId::from_raw(1)],
                    outcome: VariableId::from_raw(2),
                    adjustment: &[VariableId::from_raw(3)],
                    functional: &OutcomeFunctional::Mean,
                    continuous: None,
                },
            )
            .unwrap_err();
        assert!(err.to_string().contains("sparse cell"), "{err}");
    }
}

#[cfg(test)]
#[path = "cell_aipw_oracle_tests.rs"]
mod oracle_tests;
