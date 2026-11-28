//! Point-only randomized survival summaries with right censoring.
// SPDX-License-Identifier: MIT OR Apache-2.0

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::detach_catch;

/// Simultaneous difference band: times, difference, lower, upper, ok replicates,
/// and the exact graphless band support (`Some("supported")`) when the published
/// band and arm support match a supported band row.
type DifferenceBand = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, u32, Option<String>);
/// IPCW survival curves: times, control, treated, RMSTs, per-arm minimum event
/// risk sets, and the realized censoring-survival floor.
type IpcwSurvival = (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, Option<usize>, Option<usize>, f64);
/// IPCW cumulative incidence: times, control, treated, per-arm minimum event
/// risk sets, and the realized censoring-survival floor.
type IpcwIncidence = (Vec<f64>, Vec<f64>, Vec<f64>, Option<usize>, Option<usize>, f64);

/// Retained randomized survival or competing-risk result from Study execution.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone)]
pub struct SurvivalSection {
    pub times: Vec<f64>,
    pub control: Vec<f64>,
    pub treated: Vec<f64>,
    pub rmst_control: Option<f64>,
    pub rmst_treated: Option<f64>,
    pub target_cause: Option<i64>,
    pub tau: f64,
    pub minimum_event_risk_set: Option<usize>,
    pub minimum_horizon_risk_set: Option<usize>,
    pub uncertainty: String,
    pub rmst_difference_interval: Option<Vec<f64>>,
    pub difference_at_tau_interval: Option<Vec<f64>>,
    pub bootstrap_replicates_requested: Option<u32>,
    pub bootstrap_replicates_ok: Option<u32>,
    pub assignment_counts: (usize, usize),
    pub censoring_survival_provenance: Option<String>,
    pub difference_band: Option<DifferenceBand>,
    pub band_minimum_horizon_risk_set: Option<usize>,
    pub band_unavailable_reason: Option<String>,
}

impl From<&antecedent::SurvivalEstimate> for SurvivalSection {
    fn from(value: &antecedent::SurvivalEstimate) -> Self {
        Self {
            times: value.times.to_vec(),
            control: value.control.to_vec(),
            treated: value.treated.to_vec(),
            rmst_control: value.rmst_control,
            rmst_treated: value.rmst_treated,
            target_cause: value.target_cause,
            tau: value.tau,
            minimum_event_risk_set: value.minimum_event_risk_set,
            minimum_horizon_risk_set: value.minimum_horizon_risk_set,
            uncertainty: value.uncertainty.to_string(),
            rmst_difference_interval: value
                .rmst_difference_interval
                .map(|interval| interval.to_vec()),
            difference_at_tau_interval: value
                .difference_at_tau_interval
                .map(|interval| interval.to_vec()),
            bootstrap_replicates_requested: value.bootstrap_replicates_requested,
            bootstrap_replicates_ok: value.bootstrap_replicates_ok,
            assignment_counts: (value.assignment_counts[0], value.assignment_counts[1]),
            censoring_survival_provenance: value
                .censoring_survival_provenance
                .as_ref()
                .map(ToString::to_string),
            difference_band: value.difference_band.as_ref().map(|band| {
                (
                    band.times.to_vec(),
                    band.difference.to_vec(),
                    band.lower.to_vec(),
                    band.upper.to_vec(),
                    band.replicates_ok,
                    band.support_status.map(|status| status.as_str().to_string()),
                )
            }),
            band_minimum_horizon_risk_set: value
                .difference_band
                .as_ref()
                .and_then(|band| band.minimum_horizon_risk_set),
            band_unavailable_reason: value
                .band_unavailable_reason
                .as_ref()
                .map(ToString::to_string),
        }
    }
}

fn check_cancel(ctx: &antecedent::prelude::ExecutionContext) -> PyResult<()> {
    if ctx.cancellation.is_cancelled() {
        return Err(crate::py_err(antecedent::CausalError::Cancelled { stage: "survival" }));
    }
    Ok(())
}

fn admit_grid_copy(
    py: Python<'_>,
    n: usize,
    m: usize,
) -> PyResult<(antecedent::prelude::ExecutionContext, antecedent::execution::Retention)> {
    let cells = n
        .checked_mul(m)
        .ok_or_else(|| crate::CausalResourceError::new_err("censoring grid dimensions overflow"))?;
    let bytes = cells
        .checked_mul(std::mem::size_of::<f64>())
        .and_then(|value| u64::try_from(value).ok())
        .ok_or_else(|| crate::CausalResourceError::new_err("censoring grid byte size overflow"))?;
    let ctx = crate::py_execution_context(0, 1);
    let acquire_ctx = ctx.clone();
    let lease = detach_catch(py, move || {
        antecedent::execution::retain(&acquire_ctx, bytes).map_err(|error| match error {
            antecedent::execution::AdmissionRefusal::Cancelled => {
                crate::py_err(antecedent::CausalError::Cancelled { stage: "survival" })
            }
            error @ antecedent::execution::AdmissionRefusal::Refused(_) => {
                crate::CausalResourceError::new_err(error.to_string())
            }
        })
    })?;
    // The second detached run is a separate interrupt scope.
    crate::interrupt::link(&ctx.cancellation);
    Ok((ctx, lease))
}

// Input grids and durations have already been checked finite, so partial comparison
// is total here and treats -0.0 and +0.0 as equal, like the original equality scan.
fn grid_contains_by<F>(times: &[f64], value: f64, mut compare: F) -> bool
where
    F: FnMut(&f64, &f64) -> std::cmp::Ordering,
{
    times.binary_search_by(|time| compare(time, &value)).is_ok()
}

fn validate_ipcw_grid(
    duration: &[f64],
    times: &[f64],
    survival: &[f64],
    tau: f64,
    minimum_probability: f64,
    mut check: impl FnMut() -> PyResult<()>,
) -> PyResult<f64> {
    for &value in duration {
        check()?;
        if value <= tau
            && !grid_contains_by(times, value, |a, b| {
                a.partial_cmp(b).expect("finite grid and duration")
            })
        {
            return Err(crate::value_err(
                "times must include every observed duration at or before tau",
            ));
        }
    }
    let mut minimum_g = 1.0_f64;
    for row in survival.chunks_exact(times.len()) {
        // Check positivity before monotonicity for each row, as in the original
        // ingress. Chunking bounds the interval between cancellation polls.
        for chunk in row.chunks(4096) {
            check()?;
            if chunk
                .iter()
                .any(|value| !value.is_finite() || *value < minimum_probability || *value > 1.0)
            {
                return Err(crate::value_err(
                    "censoring survival values violate the declared positivity floor or lie outside (0, 1]",
                ));
            }
        }
        if (row[0] - 1.0).abs() > 1e-10 {
            return Err(crate::value_err(
                "censoring survival rows must start at one and be non-increasing",
            ));
        }
        for start in (1..row.len()).step_by(4096) {
            check()?;
            let end = (start + 4096).min(row.len());
            if row[start - 1..end].windows(2).any(|pair| pair[1] > pair[0] + 1e-10) {
                return Err(crate::value_err(
                    "censoring survival rows must start at one and be non-increasing",
                ));
            }
        }
        for chunk in row.chunks(4096) {
            check()?;
            minimum_g = minimum_g.min(chunk.iter().copied().fold(1.0_f64, f64::min));
        }
    }
    Ok(minimum_g)
}

#[allow(clippy::float_cmp, reason = "event flags are exactly zero or one")]
fn binary_values<T>(
    array: &Bound<'_, PyAny>,
    name: &str,
    encode: impl Fn(bool) -> T,
) -> PyResult<Vec<T>> {
    let Ok(array) = array.extract::<PyReadonlyArray1<'_, f64>>() else {
        return Ok(array.extract::<Vec<bool>>()?.into_iter().map(encode).collect());
    };
    let mut values = Vec::with_capacity(array.as_array().len());
    for &value in array.as_array() {
        if value != 0.0 && value != 1.0 {
            return Err(crate::value_err(format!("{name} values must be bool or encoded as 0/1")));
        }
        values.push(encode(value == 1.0));
    }
    crate::ingest::record_input_copy::<T>(values.len());
    Ok(values)
}

fn time_grid(times: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(array) = times.extract::<PyReadonlyArray1<'_, f64>>() {
        Ok(crate::ingest::snapshot_array(&array))
    } else {
        times.extract()
    }
}

#[allow(clippy::cast_possible_truncation, reason = "the range and integrality are checked")]
fn cause_codes(event_cause: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if let Ok(array) = event_cause.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(crate::ingest::snapshot_array(&array));
    }
    if let Ok(array) = event_cause.extract::<PyReadonlyArray1<'_, f64>>() {
        let mut values = Vec::with_capacity(array.as_array().len());
        for &value in array.as_array() {
            if !value.is_finite() || value.fract() != 0.0 {
                return Err(crate::value_err(
                    "event_cause values must be non-negative integer codes; zero denotes censoring",
                ));
            }
            if !(0.0..9_223_372_036_854_775_808.0).contains(&value) {
                return Err(crate::value_err(
                    "event_cause values must fit in non-negative 64-bit integer codes",
                ));
            }
            values.push(value as i64);
        }
        crate::ingest::record_input_copy::<i64>(values.len());
        return Ok(values);
    }
    event_cause.extract()
}

/// IPCW weighted product-limit curves using caller supplied censoring survival.
#[pyfunction]
#[allow(
    clippy::float_cmp,
    reason = "grid membership tests match exact recorded durations against exact grid times, not approximate quantities"
)]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn randomized_survival_ipcw(
    py: Python<'_>,
    duration: PyReadonlyArray1<'_, f64>,
    event_observed: &Bound<'_, PyAny>,
    treated: &Bound<'_, PyAny>,
    times: &Bound<'_, PyAny>,
    censoring_survival: PyReadonlyArray2<'_, f64>,
    tau: f64,
    minimum_probability: f64,
) -> PyResult<IpcwSurvival> {
    let duration = crate::ingest::snapshot_array(&duration);
    let times = time_grid(times)?;
    let treated = binary_values(treated, "treatment", |value| value)?;

    let g = censoring_survival.as_array();
    let event_codes = binary_values(event_observed, "event_observed", i64::from)?;
    let n = duration.len();
    if n == 0 || event_codes.len() != n || treated.len() != n || g.nrows() != n {
        return Err(crate::value_err(
            "duration, event_observed, treatment, and censoring survival rows must have equal non-zero length",
        ));
    }
    if !tau.is_finite() || tau <= 0.0 {
        return Err(crate::value_err("tau must be finite and positive"));
    }
    if !minimum_probability.is_finite() || minimum_probability <= 0.0 || minimum_probability > 1.0 {
        return Err(crate::value_err("minimum_probability must be finite and in (0, 1]"));
    }
    if duration.iter().any(|time| !time.is_finite() || *time < 0.0) {
        return Err(crate::value_err("durations must be finite and non-negative"));
    }
    if times.len() < 2
        || times.len() != g.ncols()
        || times[0] != 0.0
        || (times[times.len() - 1] - tau).abs() > 1e-10
        || times.iter().any(|time| !time.is_finite())
        || times.windows(2).any(|pair| pair[1] <= pair[0])
    {
        return Err(crate::value_err(
            "times must be a strictly increasing grid from zero through tau and match censoring_survival columns",
        ));
    }
    // Copy the Python-owned array before releasing the GIL; all grid validation
    // and estimation below then run on owned data without holding the GIL.
    let (ctx, input_lease) = admit_grid_copy(py, n, times.len())?;
    let survival = g.iter().copied().collect::<Vec<_>>();
    crate::ingest::record_input_copy::<f64>(survival.len());
    let (summary, kernel_minimum_g) = detach_catch(py, move || {
        // Moved into the closure so the lease outlives the copied buffer on every exit.
        let survival = survival;
        let minimum_g =
            validate_ipcw_grid(&duration, &times, &survival, tau, minimum_probability, || {
                check_cancel(&ctx)
            })?;
        for arm in [false, true] {
            if !(0..n).any(|i| treated[i] == arm) {
                return Err(crate::value_err(
                    "IPCW survival requires units in both treatment arms",
                ));
            }
            if !(0..n).any(|i| treated[i] == arm && duration[i] >= tau) {
                return Err(crate::value_err(
                    "tau must not exceed the observed follow-up horizon in either arm",
                ));
            }
        }
        let result = antecedent::estimate::survival::randomized_survival_ipcw_summary(
            &antecedent::estimate::survival::SurvivalRows {
                duration: &duration,
                event_code: &event_codes,
                treated: &treated,
                delayed_entry: None,
            },
            &antecedent::estimate::survival::KnownCensoring {
                times: &times,
                survival: &survival,
                minimum_probability,
            },
            tau,
            antecedent::estimate::survival::SurvivalEndpoint::Survival,
        )
        .map_err(crate::value_err)?;
        debug_assert!((minimum_g - result.1).abs() <= 1e-10);
        drop(input_lease);
        Ok(result)
    })?;
    Ok((
        summary.times,
        summary.control,
        summary.treated,
        summary.rmst_control.ok_or_else(|| crate::value_err("survival summary is missing RMST"))?,
        summary.rmst_treated.ok_or_else(|| crate::value_err("survival summary is missing RMST"))?,
        summary.minimum_event_risk_set_by_arm[0],
        summary.minimum_event_risk_set_by_arm[1],
        kernel_minimum_g,
    ))
    .inspect(|_| {
        crate::direct_publication::publish(antecedent::support::RawNativeProduct::SurvivalIpcw)
    })
}

/// IPCW Aalen-Johansen cumulative incidence with caller-supplied censoring survival.
#[pyfunction]
#[allow(
    clippy::float_cmp,
    reason = "grid membership tests match exact recorded durations against exact grid times, not approximate quantities"
)]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn randomized_cumulative_incidence_ipcw(
    py: Python<'_>,
    duration: PyReadonlyArray1<'_, f64>,
    event_cause: &Bound<'_, PyAny>,
    treated: &Bound<'_, PyAny>,
    times: &Bound<'_, PyAny>,
    censoring_survival: PyReadonlyArray2<'_, f64>,
    tau: f64,
    target_cause: i64,
    minimum_probability: f64,
) -> PyResult<IpcwIncidence> {
    let duration = crate::ingest::snapshot_array(&duration);
    let times = time_grid(times)?;
    let treated = binary_values(treated, "treatment", |value| value)?;

    let event_cause = cause_codes(event_cause)?;
    let g = censoring_survival.as_array();
    let n = duration.len();
    if n == 0 || event_cause.len() != n || treated.len() != n || g.nrows() != n {
        return Err(crate::value_err(
            "duration, event_cause, treatment, and censoring survival rows must have equal non-zero length",
        ));
    }
    if !tau.is_finite() || tau <= 0.0 || target_cause <= 0 {
        return Err(crate::value_err(
            "tau must be positive and target_cause must be a positive event code",
        ));
    }
    if !minimum_probability.is_finite() || minimum_probability <= 0.0 || minimum_probability > 1.0 {
        return Err(crate::value_err("minimum_probability must be finite and in (0, 1]"));
    }
    if duration.iter().any(|time| !time.is_finite() || *time < 0.0) {
        return Err(crate::value_err("durations must be finite and non-negative"));
    }
    if event_cause.iter().any(|&cause| cause < 0) {
        return Err(crate::value_err(
            "event_cause codes must be non-negative; zero denotes censoring",
        ));
    }
    let causes: std::collections::BTreeSet<i64> =
        event_cause.iter().copied().filter(|&c| c > 0).collect();
    if causes.len() < 2 || !causes.contains(&target_cause) {
        return Err(crate::value_err(
            "at least two event causes must be observed and target_cause must be among them",
        ));
    }
    if times.len() < 2
        || times.len() != g.ncols()
        || times[0] != 0.0
        || (times[times.len() - 1] - tau).abs() > 1e-10
        || times.iter().any(|t| !t.is_finite())
        || times.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(crate::value_err(
            "times must be a strictly increasing grid from zero through tau and match censoring_survival columns",
        ));
    }
    // The owned copy lets validation and estimation run outside the GIL.
    let (ctx, input_lease) = admit_grid_copy(py, n, times.len())?;
    let survival = g.iter().copied().collect::<Vec<_>>();
    crate::ingest::record_input_copy::<f64>(survival.len());
    let (summary, kernel_minimum_g) = detach_catch(py, move || {
        // Moved into the closure so the lease outlives the copied buffer on every exit.
        let survival = survival;
        let minimum_g =
            validate_ipcw_grid(&duration, &times, &survival, tau, minimum_probability, || {
                check_cancel(&ctx)
            })?;
        for arm in [false, true] {
            if !(0..n).any(|i| treated[i] == arm)
                || !(0..n).any(|i| treated[i] == arm && duration[i] >= tau)
            {
                return Err(crate::value_err(
                    "IPCW cumulative incidence requires both arms observed through tau",
                ));
            }
        }
        let result = antecedent::estimate::survival::randomized_survival_ipcw_summary(
            &antecedent::estimate::survival::SurvivalRows {
                duration: &duration,
                event_code: &event_cause,
                treated: &treated,
                delayed_entry: None,
            },
            &antecedent::estimate::survival::KnownCensoring {
                times: &times,
                survival: &survival,
                minimum_probability,
            },
            tau,
            antecedent::estimate::survival::SurvivalEndpoint::CumulativeIncidence { target_cause },
        )
        .map_err(crate::value_err)?;
        debug_assert!((minimum_g - result.1).abs() <= 1e-10);
        drop(input_lease);
        Ok(result)
    })?;
    Ok((
        summary.times,
        summary.control,
        summary.treated,
        summary.minimum_event_risk_set_by_arm[0],
        summary.minimum_event_risk_set_by_arm[1],
        kernel_minimum_g,
    ))
    .inspect(|_| {
        crate::direct_publication::publish(
            antecedent::support::RawNativeProduct::CumulativeIncidenceIpcw,
        )
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SurvivalSection>()?;
    module.add_function(wrap_pyfunction!(randomized_survival_ipcw, module)?)?;
    module.add_function(wrap_pyfunction!(randomized_cumulative_incidence_ipcw, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{grid_contains_by, validate_ipcw_grid};

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "The test checks exact membership against the specified equality semantics."
    )]
    fn binary_grid_membership_matches_exact_linear_equality() {
        let grid = [-0.0, 0.1, 0.5, 1.0, 3.0];
        for value in [0.0, -0.0, 0.1, 0.2, 0.5, 1.0, 3.0, 3.1] {
            let found = grid_contains_by(&grid, value, |a, b| a.partial_cmp(b).unwrap());
            assert_eq!(found, grid.contains(&value));
        }
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "The test checks exact membership against the specified equality semantics."
    )]
    fn grid_lookup_uses_logarithmic_comparisons() {
        let grid: Vec<f64> = (0..65_536).map(f64::from).collect();
        for value in [0.0, 32768.0, 65535.0, 65536.0, 32768.5] {
            let mut comparisons = 0;
            let found = grid_contains_by(&grid, value, |a, b| {
                comparisons += 1;
                a.partial_cmp(b).unwrap()
            });
            assert_eq!(found, grid.contains(&value));
            assert!(comparisons <= 18, "{comparisons} comparisons for {value}");
        }
    }

    #[test]
    fn validation_polls_cancellation_inside_a_long_row() {
        let times: Vec<f64> = (0..20_000).map(f64::from).collect();
        let values = vec![1.0; times.len()];
        let mut polls = 0;
        let result = validate_ipcw_grid(&[], &times, &values, 19_999.0, 0.1, || {
            polls += 1;
            if polls == 3 { Err(crate::CausalCancelledError::new_err("cancelled")) } else { Ok(()) }
        });
        assert!(result.is_err());
        assert_eq!(polls, 3);
    }
}
