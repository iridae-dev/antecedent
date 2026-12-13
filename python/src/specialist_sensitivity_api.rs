//! Native bindings for grouped OLS sensitivity and randomized attrition bounds.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::validate::{
    LinearAdjustmentSummary, OvbContour, OvbPoint, OvbProfile, OvbProfileSpec, ovb_contour,
    ovb_profile_from_data, randomized_attrition_bounds,
};
use pyo3::prelude::*;
use serde_json::{Value, json};

use crate::{detach_catch, py_err};

fn point_json(point: &OvbPoint) -> Value {
    json!({
        "r2dz": point.r2dz, "r2yz": point.r2yz,
        "adjusted_estimate": point.adjusted_estimate,
        "adjusted_standard_error": point.adjusted_standard_error,
        "adjusted_t": point.adjusted_t, "lower": point.lower, "upper": point.upper,
    })
}

fn contour_json(contour: &OvbContour) -> Value {
    json!({
        "alpha": contour.alpha,
        "treatment_grid": contour.treatment_grid,
        "outcome_grid": contour.outcome_grid,
        "points": contour.points.iter().map(point_json).collect::<Vec<_>>(),
    })
}

#[pyfunction]
fn ovb_contour_native(
    py: Python<'_>,
    estimate: f64,
    standard_error: f64,
    dof: f64,
    treatment_grid: Vec<f64>,
    outcome_grid: Vec<f64>,
    alpha: f64,
) -> PyResult<String> {
    detach_catch(py, move || {
        let summary =
            LinearAdjustmentSummary::new(estimate, standard_error, dof).map_err(py_err)?;
        let contour =
            ovb_contour(&summary, &treatment_grid, &outcome_grid, alpha).map_err(py_err)?;
        Ok(contour_json(&contour).to_string())
    })
}

#[pyfunction]
fn ovb_profile_native(
    py: Python<'_>,
    outcome: Vec<f64>,
    treatment: Vec<f64>,
    covariates: Vec<Vec<f64>>,
    groups: Vec<(String, Vec<usize>)>,
    multipliers: Vec<(f64, f64)>,
    treatment_grid: Vec<f64>,
    outcome_grid: Vec<f64>,
    alpha: f64,
) -> PyResult<String> {
    detach_catch(py, move || {
        let groups: Vec<_> =
            groups.iter().map(|(name, columns)| (name.as_str(), columns.as_slice())).collect();
        let spec = OvbProfileSpec {
            groups: &groups,
            multipliers: &multipliers,
            treatment_grid: &treatment_grid,
            outcome_grid: &outcome_grid,
            alpha,
        };
        let result =
            ovb_profile_from_data(&outcome, &treatment, &covariates, spec).map_err(py_err)?;
        Ok(profile_json(&result).to_string())
    })
}

pub(crate) fn profile_json(result: &OvbProfile) -> Value {
    let summary = result.summary;
    let benchmarks = result
        .benchmarks
        .iter()
        .map(|benchmark| {
            json!({
                "name": benchmark.name,
                "observed_treatment_r2": benchmark.observed_treatment_r2,
                "observed_outcome_r2": benchmark.observed_outcome_r2,
                "kd": benchmark.kd, "ky": benchmark.ky, "point": point_json(&benchmark.point),
            })
        })
        .collect::<Vec<_>>();
    json!({
        "estimate": summary.estimate, "standard_error": summary.standard_error,
        "dof": summary.dof, "contour": contour_json(&result.contour), "benchmarks": benchmarks,
    })
}

#[pyfunction]
#[pyo3(signature = (assignment, outcome, outcome_support, level))]
fn randomized_attrition_bounds_native(
    py: Python<'_>,
    assignment: Vec<u8>,
    outcome: Vec<Option<f64>>,
    outcome_support: (f64, f64),
    level: Option<f64>,
) -> PyResult<String> {
    detach_catch(py, move || {
        let result = randomized_attrition_bounds(
            &assignment,
            &outcome,
            [outcome_support.0, outcome_support.1],
            level,
        )
        .map_err(py_err)?;
        Ok(json!({
            "identified_set": {
                "lower": result.identified_set.lower, "upper": result.identified_set.upper,
            },
            "arm_sizes": result.arm_sizes, "arm_observed": result.arm_observed,
            "outcome_support": result.outcome_support,
            "sampling_interval": result.sampling_interval.map(|interval| json!({
                "lower": interval.lower, "upper": interval.upper, "level": interval.level,
            })),
        })
        .to_string())
    })
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ovb_contour_native, module)?)?;
    module.add_function(wrap_pyfunction!(ovb_profile_native, module)?)?;
    module.add_function(wrap_pyfunction!(randomized_attrition_bounds_native, module)?)?;
    Ok(())
}
