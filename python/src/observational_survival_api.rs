//! Bounded Python bridge for observational survival effects at a declared horizon.
//!
//! Python supplies the duration, event, treatment and adjustment columns and a small JSON
//! declaration (levels, horizon, censoring assumption, folds, floors, seed); the nuisance fits,
//! the cross-fitting, every refusal and the self-describing report are Rust's. A refusal
//! raises the typed exception with its reason code.

use crate::bridge::check_declared_size;
use antecedent::analysis::multi_level_treatment::AdjustmentColumn;
use antecedent::analysis::observational_survival::{
    ObservationalSurvivalEffect, ObservationalSurvivalRequest, ObservationalSurvivalSpecWire,
};
use pyo3::prelude::*;

use crate::{detach_catch, py_err, value_err, with_reason_code};

/// Estimate the declared survival effects and return the report as JSON.
///
/// `adjustment_columns[j]` is the column named `adjustment_names[j]`.
#[pyfunction]
#[pyo3(signature = (duration, event, treatment, adjustment_names, adjustment_columns, declaration_json, *, memory_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments, reason = "one request: columns, declaration and bounds")]
fn evaluate_observational_survival(
    py: Python<'_>,
    duration: Vec<f64>,
    event: Vec<f64>,
    treatment: Vec<f64>,
    adjustment_names: Vec<String>,
    adjustment_columns: Vec<Vec<f64>>,
    declaration_json: &str,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<String> {
    prepare_observational_survival(
        py,
        duration,
        event,
        treatment,
        adjustment_names,
        adjustment_columns,
        declaration_json,
    )?
    .run(py, memory_bytes, cancel)
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedObservationalSurvivalEffect {
    program: antecedent::analysis::observational_survival::PreparedObservationalSurvivalEffect,
    seed: u64,
}

#[pyfunction]
#[pyo3(signature = (duration, event, treatment, adjustment_names, adjustment_columns, declaration_json))]
#[allow(clippy::too_many_arguments, reason = "one request: columns, declaration and bounds")]
fn prepare_observational_survival(
    py: Python<'_>,
    duration: Vec<f64>,
    event: Vec<f64>,
    treatment: Vec<f64>,
    adjustment_names: Vec<String>,
    adjustment_columns: Vec<Vec<f64>>,
    declaration_json: &str,
) -> PyResult<PreparedObservationalSurvivalEffect> {
    check_declared_size(declaration_json, "observational survival")?;
    let spec: ObservationalSurvivalSpecWire = crate::bridge::from_str_bounded(
        crate::bridge::admit_text(declaration_json)?,
    )
    .map_err(|e| {
        with_reason_code(
            value_err(format!("survival_effect.invalid_request: {e}")),
            antecedent::reason::reason_code!("invalid_argument"),
        )
    })?;
    if adjustment_names.len() != adjustment_columns.len() {
        return Err(with_reason_code(
            value_err("survival_effect.invalid_request: a column is missing for a name"),
            antecedent::reason::reason_code!("invalid_argument"),
        ));
    }
    let request = ObservationalSurvivalRequest {
        duration,
        event,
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
        ObservationalSurvivalEffect::prepare(request, &ctx).map_err(crate::py_err)
    })?;
    Ok(PreparedObservationalSurvivalEffect { program, seed })
}

#[pymethods]
impl PreparedObservationalSurvivalEffect {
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
                    crate::measurement_api::measurement_value(
                        &ObservationalSurvivalEffect::measurement(),
                    ),
                );
            }
            serde_json::to_string(&report).map_err(|e| crate::serialization_err(e.to_string()))
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedObservationalSurvivalEffect>()?;
    m.add_function(wrap_pyfunction!(prepare_observational_survival, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_observational_survival, m)?)
}
