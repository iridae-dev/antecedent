//! Bounded Python bridge for multi-level observational treatment contrasts.
//!
//! Python supplies the outcome, treatment and adjustment columns and a small JSON declaration
//! (target semantics, active and control level, declared level set, folds, seed); the
//! generalized-propensity fit, the pairwise-subpopulation restriction, every refusal and the
//! self-describing report are Rust's. A refusal raises the typed exception with its reason code.

use crate::bridge::check_declared_size;
use antecedent::analysis::multi_level_treatment::{
    AdjustmentColumn, MultiLevelSpecWire, MultiLevelTreatment, MultiLevelTreatmentRequest,
};
use pyo3::prelude::*;

use crate::{detach_catch, py_err, value_err, with_reason_code};

/// Estimate the declared multi-level contrast and return the report as JSON.
///
/// `adjustment_columns[j]` is the column named `adjustment_names[j]`.
#[pyfunction]
#[pyo3(signature = (outcome, treatment, adjustment_names, adjustment_columns, declaration_json, *, memory_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments, reason = "one request: columns, declaration and bounds")]
fn evaluate_multi_level_treatment(
    py: Python<'_>,
    outcome: Vec<f64>,
    treatment: Vec<f64>,
    adjustment_names: Vec<String>,
    adjustment_columns: Vec<Vec<f64>>,
    declaration_json: &str,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<String> {
    prepare_multi_level_treatment(
        py,
        outcome,
        treatment,
        adjustment_names,
        adjustment_columns,
        declaration_json,
    )?
    .run(py, memory_bytes, cancel)
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedMultiLevelTreatment {
    program: antecedent::analysis::multi_level_treatment::PreparedMultiLevelTreatment,
    seed: u64,
}

#[pyfunction]
#[pyo3(signature = (outcome, treatment, adjustment_names, adjustment_columns, declaration_json))]
#[allow(clippy::too_many_arguments, reason = "one request: columns, declaration and bounds")]
fn prepare_multi_level_treatment(
    py: Python<'_>,
    outcome: Vec<f64>,
    treatment: Vec<f64>,
    adjustment_names: Vec<String>,
    adjustment_columns: Vec<Vec<f64>>,
    declaration_json: &str,
) -> PyResult<PreparedMultiLevelTreatment> {
    check_declared_size(declaration_json, "multi-level treatment")?;
    let spec: MultiLevelSpecWire = crate::bridge::from_str_bounded(crate::bridge::admit_text(
        declaration_json,
    )?)
    .map_err(|e| {
        with_reason_code(
            value_err(format!("treatment_levels.invalid_request: {e}")),
            antecedent::reason::reason_code!("invalid_argument"),
        )
    })?;
    if adjustment_names.len() != adjustment_columns.len() {
        return Err(with_reason_code(
            value_err("treatment_levels.invalid_request: a column is missing for a name"),
            antecedent::reason::reason_code!("invalid_argument"),
        ));
    }
    let request = MultiLevelTreatmentRequest {
        outcome,
        treatment,
        adjustment: adjustment_names
            .into_iter()
            .zip(adjustment_columns)
            .map(|(name, values)| AdjustmentColumn { name, values })
            .collect(),
        spec,
    };
    let seed = request.spec.seed;

    let ctx = crate::execution_api::context(0);
    let program = detach_catch(py, move || {
        MultiLevelTreatment::prepare(request, &ctx).map_err(crate::py_err)
    })?;
    Ok(PreparedMultiLevelTreatment { program, seed })
}

#[pymethods]
impl PreparedMultiLevelTreatment {
    #[pyo3(signature=(*,memory_bytes=None, cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let seed = self.seed;

        detach_catch(py, move || {
            let ctx = crate::transport_common::execution_context(seed, memory_bytes, cancel);
            let report = self.program.run(&ctx).map_err(py_err)?;
            let mut report = serde_json::to_value(&report)
                .map_err(|e| crate::serialization_err(e.to_string()))?;
            if let Some(map) = report.as_object_mut() {
                map.insert(
                    "measurement".to_owned(),
                    crate::measurement_api::measurement_value(&MultiLevelTreatment::measurement()),
                );
            }
            serde_json::to_string(&report).map_err(|e| crate::serialization_err(e.to_string()))
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedMultiLevelTreatment>()?;
    m.add_function(wrap_pyfunction!(prepare_multi_level_treatment, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_multi_level_treatment, m)?)
}
