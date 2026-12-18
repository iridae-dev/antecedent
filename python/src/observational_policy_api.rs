//! Bounded Python bridge for observational policy value.
//!
//! Python supplies the outcome, treatment and adjustment columns and a small JSON declaration
//! (support, objective, evaluation, the policy's actions or the held-out fraction, folds,
//! floor, seed); the nuisance fits, the learning and cross-fitting, every refusal and the
//! self-describing report are Rust's. A refusal raises the typed exception with its reason
//! code.

use crate::bridge::check_declared_size;
use antecedent::analysis::multi_level_treatment::AdjustmentColumn;
use antecedent::analysis::observational_policy::{
    CompiledObservationalPolicy, ObservationalPolicyRequest, ObservationalPolicySpecWire,
    ObservationalPolicyValue,
};
use pyo3::prelude::*;

use crate::{detach_catch, py_err, value_err, with_reason_code};

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedPolicyValue {
    plan: CompiledObservationalPolicy,
}

#[derive(IntoPyObject)]
#[allow(
    clippy::large_enum_variant,
    reason = "PyO3 converts the pyclass directly to its public Python type"
)]
enum PolicyOutput {
    Plan(PreparedPolicyValue),
    Report(String),
}

impl PreparedPolicyValue {
    fn evaluate(&self, ctx: &antecedent::prelude::ExecutionContext) -> PyResult<String> {
        let report = self.plan.execute(ctx).map_err(py_err)?;
        serde_json::to_string(&report).map_err(|e| crate::serialization_err(e.to_string()))
    }
}

#[pymethods]
impl PreparedPolicyValue {
    #[pyo3(signature = (*, seed, memory_bytes=None, cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        seed: u64,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        let ctx = crate::transport_common::execution_context(
            seed,
            memory_bytes.map(crate::bridge::Limit::get),
            cancel,
        );
        detach_catch(py, || self.evaluate(&ctx))
    }
}

/// Estimate the declared policy's value and return the report as JSON.
///
/// `adjustment_columns[j]` is the column named `adjustment_names[j]`.
#[pyfunction]
#[pyo3(signature = (outcome, treatment, adjustment_names, adjustment_columns, declaration_json, *, memory_bytes=None, cancel=None,prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "one request: columns, declaration and bounds")]
fn evaluate_observational_policy(
    py: Python<'_>,
    outcome: Vec<f64>,
    treatment: Vec<f64>,
    adjustment_names: Vec<String>,
    adjustment_columns: Vec<Vec<f64>>,
    declaration_json: &str,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
    prepare_only: bool,
) -> PyResult<PolicyOutput> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let request =
        policy_request(outcome, treatment, adjustment_names, adjustment_columns, declaration_json)?;
    detach_catch(py, move || {
        let ctx =
            crate::transport_common::execution_context(request.spec.seed, memory_bytes, cancel);
        let checked = PreparedPolicyValue {
            plan: ObservationalPolicyValue::prepare(&request, &ctx).map_err(py_err)?,
        };
        if prepare_only {
            Ok(PolicyOutput::Plan(checked))
        } else {
            checked.evaluate(&ctx).map(PolicyOutput::Report)
        }
    })
}

/// The policy request: the outcome, treatment and named adjustment columns and the parsed
/// declaration. `adjustment_columns[j]` is the column named `adjustment_names[j]`.
pub(crate) fn policy_request(
    outcome: Vec<f64>,
    treatment: Vec<f64>,
    adjustment_names: Vec<String>,
    adjustment_columns: Vec<Vec<f64>>,
    declaration_json: &str,
) -> PyResult<ObservationalPolicyRequest> {
    check_declared_size(declaration_json, "observational policy value")?;
    let spec: ObservationalPolicySpecWire = crate::bridge::from_str_bounded(
        crate::bridge::admit_text(declaration_json)?,
    )
    .map_err(|e| {
        with_reason_code(
            value_err(format!("policy_value.invalid_request: {e}")),
            antecedent::reason::reason_code!("invalid_argument"),
        )
    })?;
    if adjustment_names.len() != adjustment_columns.len() {
        return Err(with_reason_code(
            value_err("policy_value.invalid_request: a column is missing for a name"),
            antecedent::reason::reason_code!("invalid_argument"),
        ));
    }
    Ok(ObservationalPolicyRequest {
        outcome,
        treatment,
        adjustment: adjustment_names
            .into_iter()
            .zip(adjustment_columns)
            .map(|(name, values)| AdjustmentColumn { name, values })
            .collect(),
        spec,
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedPolicyValue>()?;
    m.add_function(wrap_pyfunction!(evaluate_observational_policy, m)?)
}
