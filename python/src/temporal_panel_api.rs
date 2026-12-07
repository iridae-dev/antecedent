//! Python marshal for native bounded event-to-panel preparation.
// SPDX-License-Identifier: MIT OR Apache-2.0
use pyo3::prelude::*;

#[pyfunction]
fn prepare_temporal_panel(request: &str) -> PyResult<String> {
    if request.len() > 64 * 1024 * 1024 {
        return Err(crate::value_err("panel input bounds exceeded"));
    }
    let raw: serde_json::Value = serde_json::from_str(request)
        .map_err(|e| crate::value_err(format!("invalid panel request: {e}")))?;
    let result = antecedent::analysis::temporal_panel::prepare(&raw).map_err(crate::value_err)?;
    serde_json::to_string(&result).map_err(|error| crate::serialization_err(error.to_string()))
}

fn parse(request: &str, what: &str) -> PyResult<serde_json::Value> {
    if request.len() > 64 * 1024 * 1024 {
        return Err(crate::value_err("panel input bounds exceeded"));
    }
    serde_json::from_str(request).map_err(|e| crate::value_err(format!("invalid {what}: {e}")))
}

#[pyfunction]
fn temporal_longitudinal_histories(request: &str, outcome: &str) -> PyResult<String> {
    let raw = parse(request, "panel request")?;
    let result = antecedent::analysis::temporal_panel::longitudinal_histories(&raw, outcome)
        .map_err(crate::value_err)?;
    serde_json::to_string(&result).map_err(|error| crate::serialization_err(error.to_string()))
}

#[pyfunction]
fn temporal_projection_columns(request: &str, spec: &str) -> PyResult<String> {
    let raw = parse(request, "panel request")?;
    let spec = parse(spec, "projection")?;
    let result = antecedent::analysis::temporal_panel::projection_columns(&raw, &spec)
        .map_err(crate::value_err)?;
    serde_json::to_string(&result).map_err(|error| crate::serialization_err(error.to_string()))
}

pub(crate) fn register(module: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(prepare_temporal_panel, module)?)?;
    module.add_function(wrap_pyfunction!(temporal_longitudinal_histories, module)?)?;
    module.add_function(wrap_pyfunction!(temporal_projection_columns, module)?)
}
