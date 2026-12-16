//! Bounded Python bridge for the categorical-treatment fit.
//!
//! Python supplies the outcome, adjustment columns, level labels and a small JSON declaration
//! (snapshot, adjustment names, level set, scale, reference, minimum level rows, pairs,
//! monotonicity direction, covariance kind); the dummy-coded regression, the sparse/absent-level
//! refusals, the full covariance, the Holm family, the monotonicity test, the identity digests,
//! the artifact and every refusal are Rust's. A refusal comes back as structured JSON for the
//! Python layer to raise as its own exception type; corruption and unknown versions raise
//! `CausalSerializationError`.

use crate::bridge::{artifact_refusal_json, check_declared_size};
use antecedent::analysis::categorical_treatment::{
    CategoricalPosteriorDeclaration, CategoricalRowsRequest, CategoricalSpecWire,
    CategoricalTreatment, CategoricalTreatmentArtifactError, CategoricalTreatmentIdentity,
    CategoricalTreatmentRequest,
};
use antecedent::analysis::vector_treatment::AdjustmentColumnRequest;
use pyo3::prelude::*;

use crate::{detach_catch, value_err, with_reason_code};

type EvaluatePayload = (Option<String>, Option<Vec<u8>>, Option<String>);
type ConsumePayload = (Option<String>, Option<String>);

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Declaration {
    row_snapshot: String,
    adjustment: Vec<String>,
    spec: CategoricalSpecWire,
    /// The declared prior of the optional Bayesian counterpart; absent attaches none.
    #[serde(default)]
    posterior: Option<CategoricalPosteriorDeclaration>,
}

/// The report as JSON with the unit's measurement beside it; the artifact bytes are untouched.
fn report_with_measurement(done: &CategoricalTreatment) -> PyResult<String> {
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

fn refusal_json(error: &CategoricalTreatmentArtifactError, stage: &'static str) -> Option<String> {
    let offending = match error {
        CategoricalTreatmentArtifactError::IdentityMismatch { field } => Some(*field),
        _ => None,
    };
    Some(artifact_refusal_json(stage, error.refusal()?, offending))
}

/// A non-refusal failure: a bound is a value error, everything else is a serialization error.
fn failure(error: &CategoricalTreatmentArtifactError) -> PyErr {
    match error {
        CategoricalTreatmentArtifactError::LimitsExceeded(what) => with_reason_code(
            value_err(format!("categorical_treatment.limits_exceeded: {what}")),
            antecedent::reason::reason_code!("invalid_argument"),
        ),
        other => crate::serialization_err(other.to_string()),
    }
}

fn check_size(text: &str) -> PyResult<()> {
    check_declared_size(text, "categorical treatment")
}

/// Fit the categorical regime: `(report json, artifact bytes, refusal json)`; an export over its
/// byte budget returns the report and the refusal with no artifact.
///
/// `adjustment_columns[j]` is the column of `declaration.adjustment[j]`. `sampling_weights` and
/// `cluster` (one entry per row) and `serial_lag` declare the rows' weights and dependence; each
/// is read by the matching covariance kind or refused, and is bound by the artifact digests.
#[pyfunction]
#[pyo3(signature = (outcome, adjustment_columns, levels, declaration_json, artifact_id, *, sampling_weights=None, cluster=None, serial_lag=None, memory_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments, reason = "the rows, their declarations and the artifact id")]
fn evaluate_categorical_treatment(
    py: Python<'_>,
    #[pyo3(from_py_with = crate::float_buffers::values)] outcome: Vec<f64>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] adjustment_columns: Vec<Vec<f64>>,
    levels: Vec<String>,
    declaration_json: &str,
    artifact_id: &str,
    #[pyo3(from_py_with = crate::float_buffers::optional_values)] sampling_weights: Option<
        Vec<f64>,
    >,
    cluster: Option<Vec<u32>>,
    serial_lag: Option<u64>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<EvaluatePayload> {
    prepare_categorical_treatment(
        py,
        outcome,
        adjustment_columns,
        levels,
        declaration_json,
        artifact_id,
        sampling_weights,
        cluster,
        serial_lag,
    )?
    .run(py, memory_bytes, cancel)
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedCategoricalTreatment {
    program: antecedent::analysis::categorical_treatment::PreparedCategoricalTreatment,
    artifact_id: String,
    posterior: Option<CategoricalPosteriorDeclaration>,
}

#[pyfunction]
#[pyo3(signature = (outcome, adjustment_columns, levels, declaration_json, artifact_id, *, sampling_weights=None, cluster=None, serial_lag=None))]
#[allow(clippy::too_many_arguments, reason = "the rows, their declarations and the artifact id")]
fn prepare_categorical_treatment(
    py: Python<'_>,
    #[pyo3(from_py_with = crate::float_buffers::values)] outcome: Vec<f64>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] adjustment_columns: Vec<Vec<f64>>,
    levels: Vec<String>,
    declaration_json: &str,
    artifact_id: &str,
    #[pyo3(from_py_with = crate::float_buffers::optional_values)] sampling_weights: Option<
        Vec<f64>,
    >,
    cluster: Option<Vec<u32>>,
    serial_lag: Option<u64>,
) -> PyResult<PreparedCategoricalTreatment> {
    check_size(declaration_json)?;
    let declared: Declaration = serde_json::from_str(declaration_json)
        .map_err(|e| value_err(format!("categorical_treatment.invalid_request: {e}")))?;
    if declared.adjustment.len() != adjustment_columns.len() {
        return Err(with_reason_code(
            value_err(
                "categorical_treatment.invalid_request: a column is missing for a declared name",
            ),
            antecedent::reason::reason_code!("invalid_argument"),
        ));
    }
    let posterior = declared.posterior;
    let request = CategoricalTreatmentRequest {
        outcome,
        row_snapshot: declared.row_snapshot,
        adjustment: declared
            .adjustment
            .into_iter()
            .zip(adjustment_columns)
            .map(|(name, values)| AdjustmentColumnRequest { name, values })
            .collect(),
        levels,
        spec: declared.spec,
    };
    let artifact_id = artifact_id.to_owned();
    let rows = CategoricalRowsRequest { sampling_weights, cluster, serial_lag };

    let ctx = crate::execution_api::context(0);
    let program = detach_catch(py, move || {
        CategoricalTreatment::prepare(request, rows, &ctx).map_err(crate::py_err)
    })?;
    Ok(PreparedCategoricalTreatment { program, artifact_id, posterior })
}

#[pymethods]
impl PreparedCategoricalTreatment {
    #[pyo3(signature=(*,memory_bytes=None, cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<EvaluatePayload> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let artifact_id = self.artifact_id.as_str();
        let posterior = &self.posterior;

        detach_catch(py, move || {
            let ctx = crate::transport_common::execution_context(0, memory_bytes, cancel);
            let fitted = self.program.run(&ctx);
            match fitted.and_then(|done| match posterior {
                Some(declaration) => done.with_posterior(declaration),
                None => Ok(done),
            }) {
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
            }
        })
    }
}

/// Consume an artifact by recomputation: `(report json, refusal json)`.
///
/// `expected_identity_json` is an identity the caller retained independently; a changed level
/// order, reference, scale, family, covariance kind, design, null or result is refused against
/// it.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity_json=None, *, memory_limit_bytes=None))]
fn consume_categorical_treatment_artifact(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity_json: Option<String>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<ConsumePayload> {
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let expected: Option<CategoricalTreatmentIdentity> = match expected_identity_json {
        Some(text) => {
            check_size(&text)?;
            Some(serde_json::from_str(&text).map_err(|e| {
                with_reason_code(
                    value_err(format!("categorical_treatment.invalid_identity: {e}")),
                    antecedent::reason::reason_code!("invalid_argument"),
                )
            })?)
        }
        None => None,
    };
    let ctx = crate::measured_inference_api::context(0, memory_limit_bytes, None);
    detach_catch(py, move || {
        match CategoricalTreatment::consume_with(artifact, expected.as_ref(), &ctx) {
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
    m.add_class::<PreparedCategoricalTreatment>()?;
    m.add_function(wrap_pyfunction!(prepare_categorical_treatment, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_categorical_treatment, m)?)?;
    m.add_function(wrap_pyfunction!(consume_categorical_treatment_artifact, m)?)?;
    Ok(())
}
