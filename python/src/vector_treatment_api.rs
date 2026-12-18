//! Bounded Python bridge for the joint vector-treatment fit.
//!
//! Python supplies the numeric columns and a small JSON declaration (snapshot, adjustment names,
//! per-treatment adjustment set and snapshot, covariance kind, contrasts); the joint regression,
//! the shared-adjustment-set check, the full covariance, the Holm adjustment, the joint Wald
//! test, the identity digests, the artifact and every refusal are Rust's. A refusal comes back
//! as structured JSON for the Python layer to raise as its own exception type; corruption and
//! unknown versions raise `CausalSerializationError`.

use crate::bridge::check_declared_size;
use antecedent::analysis::vector_treatment::{
    AdjustmentColumnRequest, ContrastWire, TreatmentRequest, VectorTreatment,
    VectorTreatmentIdentity, VectorTreatmentRequest,
};
use pyo3::prelude::*;

use crate::retained_program::{
    ConsumePayload, EvaluatePayload, Failed, Fitted, consume_outcome, declared_identity,
    evaluate_run, prepare_program, report_with_measurement,
};
use crate::{detach_catch, value_err, with_reason_code};

const FAMILY: &str = "vector_treatment";
/// The family kind the Python exporter wraps the artifact under (`vector_treatment.py`).
const FAMILY_KIND: &str = "vector_treatment_v1";

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TreatmentDeclaration {
    name: String,
    adjustment_set: Vec<String>,
    row_snapshot: String,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Declaration {
    row_snapshot: String,
    adjustment: Vec<String>,
    treatments: Vec<TreatmentDeclaration>,
    covariance: String,
    contrasts: Vec<ContrastWire>,
}

fn check_size(text: &str) -> PyResult<()> {
    check_declared_size(text, "vector treatment")
}

/// Fit the treatments jointly: `(report json, artifact bytes, refusal json)`; an export over its
/// byte budget returns the report and the refusal with no artifact.
///
/// `treatment_columns[i]` is the column of the treatment `declaration.treatments[i]`;
/// `adjustment_columns[j]` that of `declaration.adjustment[j]`.
#[pyfunction]
fn evaluate_vector_treatment(
    py: Python<'_>,
    #[pyo3(from_py_with = crate::float_buffers::values)] outcome: Vec<f64>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] adjustment_columns: Vec<Vec<f64>>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] treatment_columns: Vec<Vec<f64>>,
    declaration_json: &str,
    artifact_id: &str,
) -> PyResult<EvaluatePayload> {
    prepare_vector_treatment(
        py,
        outcome,
        adjustment_columns,
        treatment_columns,
        declaration_json,
        artifact_id,
    )?
    .run(py)
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedVectorTreatment {
    program: antecedent::analysis::vector_treatment::PreparedVectorTreatment,
    artifact_id: String,
}

#[pyfunction]
fn prepare_vector_treatment(
    py: Python<'_>,
    #[pyo3(from_py_with = crate::float_buffers::values)] outcome: Vec<f64>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] adjustment_columns: Vec<Vec<f64>>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] treatment_columns: Vec<Vec<f64>>,
    declaration_json: &str,
    artifact_id: &str,
) -> PyResult<PreparedVectorTreatment> {
    check_size(declaration_json)?;
    let declared: Declaration =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(declaration_json)?)
            .map_err(|e| value_err(format!("vector_treatment.invalid_request: {e}")))?;
    if declared.adjustment.len() != adjustment_columns.len()
        || declared.treatments.len() != treatment_columns.len()
    {
        return Err(with_reason_code(
            value_err("vector_treatment.invalid_request: a column is missing for a declared name"),
            antecedent::reason::reason_code!("invalid_argument"),
        ));
    }
    let request = VectorTreatmentRequest {
        outcome,
        row_snapshot: declared.row_snapshot,
        adjustment: declared
            .adjustment
            .into_iter()
            .zip(adjustment_columns)
            .map(|(name, values)| AdjustmentColumnRequest { name, values })
            .collect(),
        treatments: declared
            .treatments
            .into_iter()
            .zip(treatment_columns)
            .map(|(t, values)| TreatmentRequest {
                name: t.name,
                values,
                adjustment_set: t.adjustment_set,
                row_snapshot: t.row_snapshot,
            })
            .collect(),
        covariance: declared.covariance,
        contrasts: declared.contrasts,
    };
    let artifact_id = artifact_id.to_owned();

    let program = prepare_program(py, move |ctx| {
        VectorTreatment::prepare(request, ctx).map_err(crate::py_err)
    })?;
    Ok(PreparedVectorTreatment { program, artifact_id })
}

#[pymethods]
impl PreparedVectorTreatment {
    fn run(&self, py: Python<'_>) -> PyResult<EvaluatePayload> {
        let artifact_id = self.artifact_id.as_str();

        // Built on the calling thread: the Execution's policy is thread-local.
        let ctx = crate::execution_api::context(0);
        evaluate_run(py, ctx, FAMILY, "fit", &|ctx| {
            self.program.run(ctx).map_err(Failed::from).map(|done| -> PyResult<Fitted> {
                let exported = match done.export(artifact_id) {
                    Ok(bytes) => {
                        let identity = serde_json::to_value(done.identity())
                            .map_err(crate::value_err_display)?;
                        Ok(crate::bridge::family_output(FAMILY_KIND, &identity, &bytes)?)
                    }
                    Err(error) => Err(Failed::from(error)),
                };
                Ok(Fitted { report: report_with_measurement(&done)?, exported })
            })
        })
    }
}

/// Consume an artifact by recomputation: `(report json, refusal json)`.
///
/// `expected_identity_json` is an identity the caller retained independently; a changed
/// snapshot, adjustment set, coefficient order, design, covariance kind, contrasts, null or
/// result is refused against it.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity_json=None, *, memory_limit_bytes=None))]
fn consume_vector_treatment_artifact(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity_json: Option<String>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<ConsumePayload> {
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let expected: Option<VectorTreatmentIdentity> =
        declared_identity(expected_identity_json, FAMILY, "vector treatment")?;
    let ctx = crate::measured_inference_api::context(0, memory_limit_bytes, None);
    let artifact = crate::bridge::family_input(artifact, FAMILY_KIND)?;
    let artifact = artifact.as_slice();
    detach_catch(py, move || {
        consume_outcome(
            FAMILY,
            VectorTreatment::consume_with(artifact, expected.as_ref(), &ctx)
                .map(|done| report_with_measurement(&done))
                .map_err(Failed::from),
        )
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedVectorTreatment>()?;
    m.add_function(wrap_pyfunction!(prepare_vector_treatment, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_vector_treatment, m)?)?;
    m.add_function(wrap_pyfunction!(consume_vector_treatment_artifact, m)?)
}
