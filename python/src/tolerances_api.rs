//! Numeric tolerances Python reads from the engine instead of restating them.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::estimate::{SURVIVAL_TIME_GRID_TOLERANCE, grid_point_matches, weights_are_equal};
use antecedent::identify::sid::scenarios::SCENARIO_WEIGHT_TOLERANCE;
use pyo3::prelude::*;

/// The tolerance on declared scenario weights summing to at most one.
#[pyfunction]
fn scenario_weight_tolerance() -> f64 {
    SCENARIO_WEIGHT_TOLERANCE
}

/// The absolute tolerance within which a survival time-grid point is the horizon `tau`.
#[pyfunction]
fn survival_time_grid_tolerance() -> f64 {
    SURVIVAL_TIME_GRID_TOLERANCE
}

/// Whether the weights are equal within the engine's relative spread.
#[pyfunction]
#[pyo3(name = "weights_are_equal")]
fn weights_are_equal_py(weights: Vec<f64>) -> bool {
    weights_are_equal(&weights)
}

/// Indices of the grid points that match `target` within the engine's grid tolerance, an exact
/// match first.
#[pyfunction]
#[pyo3(name = "grid_point_matches")]
fn grid_point_matches_py(points: Vec<f64>, target: f64) -> Vec<usize> {
    grid_point_matches(&points, target)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(scenario_weight_tolerance, module)?)?;
    module.add_function(wrap_pyfunction!(survival_time_grid_tolerance, module)?)?;
    module.add_function(wrap_pyfunction!(weights_are_equal_py, module)?)?;
    module.add_function(wrap_pyfunction!(grid_point_matches_py, module)?)?;
    Ok(())
}
