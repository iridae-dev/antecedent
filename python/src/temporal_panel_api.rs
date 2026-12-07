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

pub(crate) fn register(module: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(prepare_temporal_panel, module)?)
}
