//! Numeric tolerances Python reads from the engine instead of restating them.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::identify::sid::scenarios::SCENARIO_WEIGHT_TOLERANCE;
use pyo3::prelude::*;

/// Relative and absolute tolerance within which a declared grid coordinate (a dose, a
/// sensitivity parameter) is the same grid point.
const GRID_MATCH_TOLERANCE: f64 = 1e-12;

/// Relative spread within which a set of draw weights is equal.
const EQUAL_WEIGHT_RELATIVE_SPREAD: f64 = 1e-12;

/// The tolerance on declared scenario weights summing to at most one.
#[pyfunction]
fn scenario_weight_tolerance() -> f64 {
    SCENARIO_WEIGHT_TOLERANCE
}

/// Whether the weights are equal within the engine's relative spread.
#[pyfunction]
fn weights_are_equal(weights: Vec<f64>) -> bool {
    let (min, max) = weights
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), w| (lo.min(*w), hi.max(*w)));
    weights.is_empty() || (max - min) <= EQUAL_WEIGHT_RELATIVE_SPREAD * max
}

/// Indices of the grid points that match `target` within the engine's grid tolerance, an exact
/// match first.
#[pyfunction]
#[allow(clippy::float_cmp, reason = "an exact grid match is tried before the tolerance")]
fn grid_point_matches(points: Vec<f64>, target: f64) -> Vec<usize> {
    let exact: Vec<usize> = (0..points.len()).filter(|&i| points[i] == target).collect();
    if !exact.is_empty() {
        return exact;
    }
    (0..points.len())
        .filter(|&i| {
            let gap = (points[i] - target).abs();
            gap <= GRID_MATCH_TOLERANCE
                .max(GRID_MATCH_TOLERANCE * points[i].abs().max(target.abs()))
        })
        .collect()
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(scenario_weight_tolerance, module)?)?;
    module.add_function(wrap_pyfunction!(weights_are_equal, module)?)?;
    module.add_function(wrap_pyfunction!(grid_point_matches, module)?)?;
    Ok(())
}
