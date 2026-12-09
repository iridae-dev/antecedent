//! Lag-aligned sample planning for temporal discovery.
//!
//! This module owns the lag-gather hot path ([`LaggedSamplePlan`]).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{KernelPolicy, Lag, VariableId};

use crate::column::{ColumnView, Float64Column};
use crate::dataset::TimeSeriesData;
use crate::error::DataError;
use crate::reference::ReferencePointPolicy;
use crate::table::TableView;

/// Lag-alignment cache for a regular series of length `series_len`.
///
/// For `max_lag = τ_max` under [`ReferencePointPolicy::SeriesOrigin`], effective
/// samples are times `t = τ_max .. series_len-1` (`n = series_len - τ_max`).
/// Sample `i` at lag `τ` reads raw row `base_t + i - τ`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LagMap {
    series_len: usize,
    max_lag: u32,
    n_effective: usize,
    base_t: usize,
    reference: ReferencePointPolicy,
}

impl LagMap {
    /// Build a lag map with the default series-origin reference policy.
    ///
    /// # Errors
    ///
    /// Empty series, or `max_lag >= series_len`.
    pub fn new(series_len: usize, max_lag: u32) -> Result<Self, DataError> {
        Self::with_reference(series_len, max_lag, ReferencePointPolicy::SeriesOrigin)
    }

    /// Build a lag map under an explicit reference-point policy.
    ///
    /// # Errors
    ///
    /// Empty series, invalid lag, or origin out of range.
    pub fn with_reference(
        series_len: usize,
        max_lag: u32,
        reference: ReferencePointPolicy,
    ) -> Result<Self, DataError> {
        let (base_t, n_effective) = reference.base_and_n(series_len, max_lag)?;
        Ok(Self { series_len, max_lag, n_effective, base_t, reference })
    }

    /// Series length.
    #[must_use]
    pub const fn series_len(&self) -> usize {
        self.series_len
    }

    /// Configured maximum lag.
    #[must_use]
    pub const fn max_lag(&self) -> u32 {
        self.max_lag
    }

    /// Number of aligned samples.
    #[must_use]
    pub const fn n_effective(&self) -> usize {
        self.n_effective
    }

    /// Raw row read by sample 0 at lag 0 (`series_len - n_effective`); sample `i` at lag
    /// `l` reads `base_row() + i - l`.
    #[must_use]
    pub(crate) const fn base_row(&self) -> usize {
        self.base_t
    }

    /// Reference-point policy used to build this map.
    #[must_use]
    pub const fn reference(&self) -> ReferencePointPolicy {
        self.reference
    }

    /// Raw row index for sample `i` at the given lag.
    ///
    /// # Panics
    ///
    /// Panics if `i >= n_effective` or `lag.raw() > max_lag` (checked in release builds too:
    /// an out-of-range lag would otherwise silently read a different row).
    #[must_use]
    pub fn row_index(&self, lag: Lag, sample_i: usize) -> usize {
        assert!(sample_i < self.n_effective, "sample index out of range");
        assert!(lag.raw() <= self.max_lag, "lag exceeds max_lag");
        self.base_t + sample_i - lag.raw() as usize
    }

    /// Fill `out` with raw row indexes for `lag` (`out.len()` must equal `n_effective`).
    ///
    /// # Errors
    ///
    /// Length mismatch or lag exceeding `max_lag`.
    #[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
    pub fn fill_row_indexes(&self, lag: Lag, out: &mut [usize]) -> Result<(), DataError> {
        if out.len() != self.n_effective {
            return Err(DataError::LengthMismatch {
                expected: self.n_effective,
                actual: out.len(),
                context: "lag-map row index buffer",
            });
        }
        if lag.raw() > self.max_lag {
            return Err(DataError::exceeds_limit(
                "lag",
                u64::from(lag.raw()),
                u64::from(self.max_lag),
            ));
        }
        // `lag <= max_lag <= base_t` and `i < n_effective`, checked above.
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.base_t + i - lag.raw() as usize;
        }
        Ok(())
    }
}

/// Reject datasets whose analysis mask hides rows: lag gathers index raw rows,
/// so lagged temporal analysis (discovery and estimation) requires the full
/// contiguous series.
pub(crate) fn ensure_unmasked(data: &TimeSeriesData) -> Result<(), DataError> {
    if let Some(mask) = data.storage().analysis_mask()
        && !mask.is_all_valid()
    {
        return Err(DataError::IncompleteSeries {
            id: None,
            message: "analysis mask hides rows; lagged temporal analysis requires complete series",
        });
    }
    Ok(())
}

/// Reject float columns with missing values before a lag gather (values under
/// null slots are sentinels and must never be consumed).
pub(crate) fn ensure_complete_float(src: &Float64Column) -> Result<(), DataError> {
    if !src.validity.is_all_valid() {
        return Err(DataError::IncompleteSeries {
            id: Some(src.id),
            message: "missing values in series; lagged temporal analysis requires complete series",
        });
    }
    Ok(())
}

/// One planned lagged column.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct LaggedColumn {
    /// Variable.
    pub variable: VariableId,
    /// Lag relative to the contemporaneous sample time.
    pub lag: Lag,
}

/// Reusable plan for gathering a fixed set of lagged columns.
#[derive(Clone, Debug)]
pub struct LaggedSamplePlan {
    columns: Arc<[LaggedColumn]>,
    lag_map: Arc<LagMap>,
}

impl LaggedSamplePlan {
    /// Plan lagged columns for a series length / max lag (series-origin reference).
    ///
    /// # Errors
    ///
    /// Invalid lag map, empty column list, or a column lag exceeding `max_lag`.
    pub fn new(
        series_len: usize,
        max_lag: u32,
        columns: impl Into<Arc<[LaggedColumn]>>,
    ) -> Result<Self, DataError> {
        Self::with_reference(series_len, max_lag, ReferencePointPolicy::SeriesOrigin, columns)
    }

    /// Plan lagged columns under an explicit reference-point policy.
    ///
    /// # Errors
    ///
    /// Invalid lag map, empty column list, or a column lag exceeding `max_lag`.
    pub fn with_reference(
        series_len: usize,
        max_lag: u32,
        reference: ReferencePointPolicy,
        columns: impl Into<Arc<[LaggedColumn]>>,
    ) -> Result<Self, DataError> {
        let columns = columns.into();
        if columns.is_empty() {
            return Err(DataError::empty("sample plan columns"));
        }
        let lag_map = Arc::new(LagMap::with_reference(series_len, max_lag, reference)?);
        Self::validate_columns(lag_map.max_lag(), &columns)?;
        Ok(Self { columns, lag_map })
    }

    /// Build a plan that reuses a shared lag map and column list (multi-env / panel).
    ///
    /// # Errors
    ///
    /// Empty column list, or a column lag exceeding the shared map's `max_lag`.
    #[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
    pub fn with_shared(
        lag_map: Arc<LagMap>,
        columns: Arc<[LaggedColumn]>,
    ) -> Result<Self, DataError> {
        if columns.is_empty() {
            return Err(DataError::empty("sample plan columns"));
        }
        Self::validate_columns(lag_map.max_lag(), &columns)?;
        Ok(Self { columns, lag_map })
    }

    fn validate_columns(max_lag: u32, columns: &[LaggedColumn]) -> Result<(), DataError> {
        for c in columns {
            if c.lag.raw() > max_lag {
                return Err(DataError::exceeds_limit(
                    "planned column lag",
                    u64::from(c.lag.raw()),
                    u64::from(max_lag),
                ));
            }
        }
        Ok(())
    }

    /// Planned columns.
    #[must_use]
    pub fn columns(&self) -> &[LaggedColumn] {
        &self.columns
    }

    /// Shared column Arc (for multi-env plan reuse).
    #[must_use]
    pub fn columns_arc(&self) -> &Arc<[LaggedColumn]> {
        &self.columns
    }

    /// Lag map.
    #[must_use]
    pub fn lag_map(&self) -> &LagMap {
        &self.lag_map
    }

    /// Shared lag-map Arc (identical lengths can share one map).
    #[must_use]
    #[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
    pub fn lag_map_arc(&self) -> &Arc<LagMap> {
        &self.lag_map
    }

    /// Effective sample size.
    #[must_use]
    pub fn n_effective(&self) -> usize {
        self.lag_map.n_effective
    }

    /// Borrow the planned lag-aligned columns and, when requested, mark complete windows.
    ///
    /// # Errors
    ///
    /// The same input refusals as [`Self::prepare`] or [`Self::prepare_with_gaps`].
    pub fn borrow_columns<'a>(
        &self,
        data: &'a TimeSeriesData,
        allow_gaps: bool,
    ) -> Result<LaggedColumnViews<'a>, DataError> {
        self.validate_data(data)?;
        let n = self.lag_map.n_effective;
        let mut columns = Vec::with_capacity(self.columns.len());
        let mut complete = allow_gaps.then(|| vec![true; n]);
        for column in self.columns.iter() {
            let source = lag_float_column(data, column.variable)?;
            let start = self.lag_map.row_index(column.lag, 0);
            if let Some(complete) = &mut complete {
                for (index, valid) in complete.iter_mut().enumerate() {
                    *valid = *valid && source.validity.is_valid(start + index);
                }
            } else {
                ensure_complete_float(source)?;
            }
            columns.push(&source.values[start..start + n]);
        }
        Ok(LaggedColumnViews { columns, complete })
    }

    fn validate_data(&self, data: &TimeSeriesData) -> Result<(), DataError> {
        if data.row_count() != self.lag_map.series_len {
            return Err(DataError::LengthMismatch {
                expected: self.lag_map.series_len,
                actual: data.row_count(),
                context: "time series length vs sample plan",
            });
        }
        ensure_unmasked(data)
    }

    /// Gather planned columns into `workspace` (grows once, then reuses capacity).
    ///
    /// # Errors
    ///
    /// Missing / non-float64 columns, series length mismatch, or incomplete
    /// series (missing values or a row-hiding analysis mask).
    pub fn prepare<'a>(
        &'a self,
        data: &TimeSeriesData,
        workspace: &'a mut LaggedSampleWorkspace,
        policy: &KernelPolicy,
    ) -> Result<LaggedPreparedSample<'a>, DataError> {
        self.gather(data, workspace, *policy, false)?;
        Ok(self.borrow_sample(workspace))
    }

    /// Like [`Self::prepare`], but a window that contains a missing value is kept in place
    /// instead of refusing the series, and `complete[i]` says whether window `i` is intact.
    ///
    /// Row `i` stays at its original time: sample `i` at lag `l` still reads raw row
    /// `base_row + i - l`, so no lag ever crosses a gap and no later row moves earlier.
    /// The values of an incomplete window are not meaningful and must be skipped by the
    /// caller using `complete`. A row-hiding analysis mask still refuses.
    ///
    /// # Errors
    ///
    /// Missing / non-float64 columns, series length mismatch, or a row-hiding analysis mask.
    pub fn prepare_with_gaps<'a>(
        &'a self,
        data: &TimeSeriesData,
        workspace: &'a mut LaggedSampleWorkspace,
        policy: &KernelPolicy,
    ) -> Result<GappedSample<'a>, DataError> {
        let complete = self.gather(data, workspace, *policy, true)?;
        Ok(GappedSample {
            sample: self.borrow_sample(workspace),
            complete: complete.unwrap_or_default(),
        })
    }

    /// Like [`Self::prepare_with_gaps`], with the incomplete windows removed from the sample.
    ///
    /// The returned sample holds only the intact windows, in time order, each with its own
    /// lags read at its original time; `complete[i]` tells which of the plan's windows they
    /// are (window `i` is the one whose anchor is `base_row + i`), so a caller that needs the
    /// time axis (a block bootstrap that must not cross a gap) still has it. A series without
    /// gaps returns exactly the sample [`Self::prepare`] returns.
    ///
    /// # Errors
    ///
    /// As [`Self::prepare_with_gaps`].
    pub fn prepare_complete_windows<'a>(
        &'a self,
        data: &TimeSeriesData,
        workspace: &'a mut LaggedSampleWorkspace,
        policy: &KernelPolicy,
    ) -> Result<(LaggedPreparedSample<'a>, Vec<bool>), DataError> {
        let complete = self.gather(data, workspace, *policy, true)?.unwrap_or_default();
        let n = self.lag_map.n_effective;
        let ncols = self.columns.len();
        let kept = complete.iter().filter(|intact| **intact).count();
        if kept < n {
            // Compact each column block in place, front to back: a destination index never
            // exceeds its source index, and a block's destination ends where the next
            // block's source begins, so no unread value is overwritten.
            for c in 0..ncols {
                let mut write = c * kept;
                for (i, intact) in complete.iter().enumerate() {
                    if *intact {
                        workspace.values[write] = workspace.values[c * n + i];
                        write += 1;
                    }
                }
            }
        }
        let sample = LaggedPreparedSample {
            n: kept,
            ncols,
            values: &workspace.values[..kept * ncols],
            columns: &self.columns,
            dropped: DropSummary { requested: self.lag_map.series_len, retained: kept },
        };
        Ok((sample, complete))
    }

    /// Fill `workspace` with the planned columns. With `allow_gaps`, returns which windows are
    /// intact instead of refusing a column with missing values.
    fn gather(
        &self,
        data: &TimeSeriesData,
        workspace: &mut LaggedSampleWorkspace,
        _policy: KernelPolicy,
        allow_gaps: bool,
    ) -> Result<Option<Vec<bool>>, DataError> {
        self.validate_data(data)?;
        let n = self.lag_map.n_effective;
        let ncols = self.columns.len();
        workspace.prepare(n, ncols);
        let mut complete = allow_gaps.then(|| vec![true; n]);

        for (c, col) in self.columns.iter().enumerate() {
            let src = lag_float_column(data, col.variable)?;
            if !allow_gaps {
                ensure_complete_float(src)?;
            }
            // Lag `lag` reads the contiguous raw rows `start..start + n` (as
            // `borrow_columns` slices them), so the window is copied whole: no row map is
            // built and no indirect gather runs.
            let start = self.lag_map.row_index(col.lag, 0);
            if let Some(complete) = complete.as_mut() {
                for (index, slot) in complete.iter_mut().enumerate() {
                    *slot = *slot && src.validity.is_valid(start + index);
                }
            }
            workspace.values[c * n..(c + 1) * n].copy_from_slice(&src.values[start..start + n]);
        }
        Ok(complete)
    }

    fn borrow_sample<'a>(
        &'a self,
        workspace: &'a LaggedSampleWorkspace,
    ) -> LaggedPreparedSample<'a> {
        let n = self.lag_map.n_effective;
        let ncols = self.columns.len();
        LaggedPreparedSample {
            n,
            ncols,
            values: &workspace.values[..n * ncols],
            columns: &self.columns,
            dropped: DropSummary { requested: self.lag_map.series_len, retained: n },
        }
    }
}

fn lag_float_column(data: &TimeSeriesData, id: VariableId) -> Result<&Float64Column, DataError> {
    match data.column(id)? {
        ColumnView::Float64(column) => Ok(column),
        _ => Err(DataError::TypeMismatch { id, expected: "float64" }),
    }
}

/// Lag-aligned views on the source series.
#[derive(Clone, Debug)]
pub struct LaggedColumnViews<'a> {
    /// The planned columns, in order.
    pub columns: Vec<&'a [f64]>,
    /// Complete-window flags when gaps are allowed.
    pub complete: Option<Vec<bool>>,
}

/// A lagged sample whose windows may contain missing values, with the windows that do not.
#[derive(Clone, Debug)]
pub struct GappedSample<'a> {
    /// Gathered windows, in original time order. Values of an incomplete window are not
    /// meaningful.
    pub sample: LaggedPreparedSample<'a>,
    /// `complete[i]` is true when every planned column of window `i` is observed.
    pub complete: Vec<bool>,
}

/// Caller-owned scratch for repeated [`LaggedSamplePlan::prepare`] calls.
#[derive(Clone, Debug, Default)]
pub struct LaggedSampleWorkspace {
    /// Reused row-index buffer (length = `n_effective`).
    pub row_indexes: Vec<usize>,
    /// Column-major gathered values (`ncols * n`).
    pub values: Vec<f64>,
    capacity_n: usize,
    capacity_cols: usize,
}

impl LaggedSampleWorkspace {
    /// Ensure capacity for `n` rows and `ncols` columns (grows, never shrinks).
    pub fn prepare(&mut self, n: usize, ncols: usize) {
        if self.row_indexes.len() < n {
            self.row_indexes.resize(n, 0);
        }
        let need = n.saturating_mul(ncols);
        if self.values.len() < need {
            self.values.resize(need, 0.0);
        }
        self.capacity_n = self.capacity_n.max(n);
        self.capacity_cols = self.capacity_cols.max(ncols);
    }

    /// Peak row capacity retained.
    #[must_use]
    pub const fn capacity_n(&self) -> usize {
        self.capacity_n
    }

    /// Peak column capacity retained.
    #[must_use]
    pub const fn capacity_cols(&self) -> usize {
        self.capacity_cols
    }
}

/// Rows dropped vs retained when aligning lags.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DropSummary {
    /// Raw series length.
    pub requested: usize,
    /// Effective aligned samples.
    pub retained: usize,
}

/// Borrowed prepared sample (views into a [`LaggedSampleWorkspace`]).
#[derive(Clone, Copy, Debug)]
pub struct LaggedPreparedSample<'a> {
    /// Effective sample size.
    pub n: usize,
    /// Number of lagged columns.
    pub ncols: usize,
    /// Column-major values (`ncols` blocks of length `n`).
    pub values: &'a [f64],
    /// Column descriptors aligned with `values` blocks.
    pub columns: &'a [LaggedColumn],
    /// Drop summary.
    pub dropped: DropSummary,
}

impl LaggedPreparedSample<'_> {
    /// Borrow column `c` as a contiguous slice of length `n`.
    #[must_use]
    pub fn column(&self, c: usize) -> &[f64] {
        &self.values[c * self.n..(c + 1) * self.n]
    }
}

impl TimeSeriesData {
    /// Plan a lagged sample for discovery / CI queries.
    ///
    /// # Errors
    ///
    /// Propagates [`LaggedSamplePlan::new`] errors.
    pub fn plan_lagged_sample(
        &self,
        max_lag: u32,
        columns: impl Into<Arc<[LaggedColumn]>>,
    ) -> Result<LaggedSamplePlan, DataError> {
        LaggedSamplePlan::new(self.row_count(), max_lag, columns)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use antecedent_core::{Lag, VariableId};

    use super::*;
    use crate::testing::{float_series, float_series_with_gap, float_series_with_mask};

    #[test]
    #[should_panic(expected = "lag exceeds max_lag")]
    fn row_index_rejects_out_of_range_lag_in_release_builds_too() {
        let map = LagMap::new(20, 2).unwrap();
        let _ = map.row_index(Lag::from_raw(3), 0);
    }

    #[test]
    fn lag_map_row_index_is_base_minus_lag() {
        // (case, rows, max lag, lag, effective row, expected source row)
        let cases = [
            ("max lag at first row", 20, 2, 2, 0, 0),
            ("contemporaneous at last row", 20, 2, 0, 17, 19),
            ("contemporaneous at first row", 10, 2, 0, 0, 2),
            ("max lag at first row, short series", 10, 2, 2, 0, 0),
            ("lag 1 at row 3", 10, 2, 1, 3, 2 + 3 - 1),
        ];
        for (case, rows, max_lag, lag, row, expected) in cases {
            let map = LagMap::new(rows, max_lag).unwrap();
            assert_eq!(map.row_index(Lag::from_raw(lag), row), expected, "{case}");
        }
        assert_eq!(LagMap::new(10, 2).unwrap().n_effective(), 8);
    }

    #[test]
    fn prepare_refuses_a_missing_value_and_a_row_hiding_analysis_mask() {
        // (case, series, the variable the refusal names)
        let cases = [
            ("missing value", float_series_with_gap(20, 1, 3), Some(VariableId::from_raw(0))),
            ("analysis mask", float_series_with_mask(20, 1, 3), None),
        ];
        for (case, data, named) in cases {
            let cols = Arc::from([LaggedColumn {
                variable: VariableId::from_raw(0),
                lag: Lag::CONTEMPORANEOUS,
            }]);
            let plan = data.plan_lagged_sample(2, cols).unwrap();
            let mut ws = LaggedSampleWorkspace::default();
            let err = plan.prepare(&data, &mut ws, &KernelPolicy::default_policy()).unwrap_err();
            assert!(
                matches!(err, DataError::IncompleteSeries { id, .. } if id == named),
                "{case}: {err:?}"
            );
        }
    }

    #[test]
    fn row_index_past_u32_max_is_not_truncated() {
        let past = usize::try_from(u32::MAX).expect("row") + 1;
        let map = LagMap::new(past + 1, 0).expect("lag map");
        let row = map.row_index(Lag::CONTEMPORANEOUS, past);
        assert_eq!(row, past);
        assert!(u32::try_from(row).is_err());
    }

    #[test]
    fn prepare_gathers_lagged_values() {
        let data = float_series(20, 2);
        let cols = Arc::from([
            LaggedColumn { variable: VariableId::from_raw(0), lag: Lag::CONTEMPORANEOUS },
            LaggedColumn { variable: VariableId::from_raw(0), lag: Lag::from_raw(2) },
            LaggedColumn { variable: VariableId::from_raw(1), lag: Lag::from_raw(1) },
        ]);
        let plan = data.plan_lagged_sample(2, cols).unwrap();
        let mut ws = LaggedSampleWorkspace::default();
        let prep = plan.prepare(&data, &mut ws, &KernelPolicy::default_policy()).unwrap();
        assert_eq!(prep.n, 18);
        assert!((prep.column(0)[0] - 2.0).abs() < 1e-12);
        assert!((prep.column(1)[0] - 0.0).abs() < 1e-12);
        assert!((prep.column(2)[0] - 101.0).abs() < 1e-12);
    }

    #[test]
    fn repeated_prepare_reuses_workspace_capacity() {
        let data = float_series(100, 3);
        let cols = Arc::from([
            LaggedColumn { variable: VariableId::from_raw(0), lag: Lag::CONTEMPORANEOUS },
            LaggedColumn { variable: VariableId::from_raw(1), lag: Lag::from_raw(3) },
            LaggedColumn { variable: VariableId::from_raw(2), lag: Lag::from_raw(1) },
        ]);
        let plan = data.plan_lagged_sample(3, cols).unwrap();
        let mut ws = LaggedSampleWorkspace::default();
        let _ = plan.prepare(&data, &mut ws, &KernelPolicy::default_policy()).unwrap();
        let cap_n = ws.capacity_n();
        let cap_c = ws.capacity_cols();
        let values_cap = ws.values.capacity();
        let idx_cap = ws.row_indexes.capacity();
        for _ in 0..50 {
            let _ = plan.prepare(&data, &mut ws, &KernelPolicy::default_policy()).unwrap();
            assert_eq!(ws.capacity_n(), cap_n);
            assert_eq!(ws.capacity_cols(), cap_c);
            assert_eq!(ws.values.capacity(), values_cap);
            assert_eq!(ws.row_indexes.capacity(), idx_cap);
        }
    }
}
