//! Bounded Python bridge for the joint vector-treatment fit.
//!
//! Python supplies the numeric columns and a small JSON declaration (snapshot, adjustment names,
//! per-treatment adjustment set and snapshot, covariance kind, contrasts); the joint regression,
//! the shared-adjustment-set check, the full covariance, the Holm adjustment, the joint Wald
//! test, the identity digests, the artifact and every refusal are Rust's. A refusal comes back
//! as structured JSON for the Python layer to raise as its own exception type; corruption and
//! unknown versions raise `CausalSerializationError`.

use crate::bridge::{artifact_refusal_json, check_declared_size};
use antecedent::analysis::vector_treatment::{
    AdjustmentColumnRequest, ContrastWire, TreatmentRequest, VectorTreatment,
    VectorTreatmentArtifactError, VectorTreatmentIdentity, VectorTreatmentRequest,
};
use pyo3::prelude::*;

use crate::{detach_catch, value_err, with_reason_code};

type EvaluatePayload = (Option<String>, Option<Vec<u8>>, Option<String>);
type ConsumePayload = (Option<String>, Option<String>);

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

fn refusal_json(error: &VectorTreatmentArtifactError, stage: &'static str) -> Option<String> {
    let offending = match error {
        VectorTreatmentArtifactError::IdentityMismatch { field } => Some(*field),
        _ => None,
    };
    Some(artifact_refusal_json(stage, error.refusal()?, offending))
}

/// The report as JSON with the unit's measurement beside it; the artifact bytes are untouched.
fn report_with_measurement(done: &VectorTreatment) -> PyResult<String> {
    let mut report =
        serde_json::to_value(done.report()).map_err(|e| crate::serialization_err(e.to_string()))?;
    if let Some(map) = report.as_object_mut() {
        map.insert(
            "measurement".to_owned(),
            crate::measurement_api::measurement_value(&done.measurement()),
        );
    }
    serde_json::to_string(&report).map_err(|e| crate::serialization_err(e.to_string()))
}

/// A non-refusal failure: a bound is a value error, everything else is a serialization error.
fn failure(error: &VectorTreatmentArtifactError) -> PyErr {
    match error {
        VectorTreatmentArtifactError::LimitsExceeded(what) => with_reason_code(
            value_err(format!("vector_treatment.limits_exceeded: {what}")),
            antecedent::reason::reason_code!("invalid_argument"),
        ),
        other => crate::serialization_err(other.to_string()),
    }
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
    let declared: Declaration = serde_json::from_str(declaration_json)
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

    let ctx = crate::execution_api::context(0);
    let program =
        detach_catch(py, move || VectorTreatment::prepare(request, &ctx).map_err(crate::py_err))?;
    Ok(PreparedVectorTreatment { program, artifact_id })
}

#[pymethods]
impl PreparedVectorTreatment {
    fn run(&self, py: Python<'_>) -> PyResult<EvaluatePayload> {
        let artifact_id = self.artifact_id.as_str();

        // Built on the calling thread: the Execution's policy is thread-local.
        let ctx = crate::execution_api::context(0);
        detach_catch(py, move || match self.program.run(&ctx) {
            Ok(done) => {
                let report = report_with_measurement(&done)?;
                // An export over its byte budget refuses on its own: the fit is complete and its
                // report returns with the refusal in place of the artifact.
                match done.export(artifact_id) {
                    Ok(bytes) => Ok((Some(report), Some(bytes), None)),
                    Err(error) => match refusal_json(&error, "export") {
                        Some(json) => Ok((Some(report), None, Some(json))),
                        None => Err(failure(&error)),
                    },
                }
            }
            Err(error) => match refusal_json(&error, "fit") {
                Some(json) => Ok((None, None, Some(json))),
                None => Err(failure(&error)),
            },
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
    let expected: Option<VectorTreatmentIdentity> = match expected_identity_json {
        Some(text) => {
            check_size(&text)?;
            Some(serde_json::from_str(&text).map_err(|e| {
                with_reason_code(
                    value_err(format!("vector_treatment.invalid_identity: {e}")),
                    antecedent::reason::reason_code!("invalid_argument"),
                )
            })?)
        }
        None => None,
    };
    let ctx = crate::measured_inference_api::context(0, memory_limit_bytes, None);
    detach_catch(py, move || {
        match VectorTreatment::consume_with(artifact, expected.as_ref(), &ctx) {
            Ok(done) => {
                let report = report_with_measurement(&done)?;
                Ok((Some(report), None))
            }
            Err(error) => match refusal_json(&error, "consume") {
                Some(json) => Ok((None, Some(json))),
                None => Err(failure(&error)),
            },
        }
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedVectorTreatment>()?;
    m.add_function(wrap_pyfunction!(prepare_vector_treatment, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_vector_treatment, m)?)?;
    m.add_function(wrap_pyfunction!(consume_vector_treatment_artifact, m)?)
}
