//! Supplied randomized treatment arms and a fixed quantile grid.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::{
    PreparedCalculation, RandomizedQuantileEffect, prepare_randomized_quantile_on_grid,
};
use pyo3::prelude::*;

use crate::{detach_catch, py_err};

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedRandomizedQuantile {
    program: PreparedCalculation<RandomizedQuantileEffect, antecedent::CausalError>,
}

/// Quantile difference, individual arm quantiles and the full influence diagnostics.
#[pyclass(get_all, frozen, module = "antecedent._native")]
struct RandomizedQuantileResult {
    tau: f64,
    difference: f64,
    control_quantile: f64,
    treated_quantile: f64,
    densities: (f64, f64),
    influence: Vec<f64>,
    se: f64,
    interval_95: (f64, f64),
    n_control: usize,
    n_treated: usize,
    thresholds: Vec<f64>,
}

#[pymethods]
impl PreparedRandomizedQuantile {
    fn run(&self, py: Python<'_>) -> PyResult<RandomizedQuantileResult> {
        let ctx = crate::execution_api::context(0);
        detach_catch(py, || {
            let result = self.program.run(&ctx).map_err(py_err)?;
            Ok(RandomizedQuantileResult {
                tau: result.tau,
                difference: result.difference,
                control_quantile: result.control_quantile,
                treated_quantile: result.treated_quantile,
                densities: result.densities.into(),
                influence: result.influence,
                se: result.se,
                interval_95: result.interval_95.into(),
                n_control: result.n_control,
                n_treated: result.n_treated,
                thresholds: result.thresholds,
            })
        })
    }
}

#[pyfunction]
fn prepare_randomized_quantile_grid(
    py: Python<'_>,
    outcome: Vec<f64>,
    treated: Vec<bool>,
    thresholds: Vec<f64>,
    tau: f64,
) -> PyResult<PreparedRandomizedQuantile> {
    let ctx = crate::execution_api::context(0);
    detach_catch(py, move || {
        let program = prepare_randomized_quantile_on_grid(outcome, treated, thresholds, tau, &ctx)
            .map_err(py_err)?;
        Ok(PreparedRandomizedQuantile { program })
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedRandomizedQuantile>()?;
    module.add_class::<RandomizedQuantileResult>()?;
    module.add_function(wrap_pyfunction!(prepare_randomized_quantile_grid, module)?)
}
