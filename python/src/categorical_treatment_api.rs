//! Bounded Python bridge for the categorical-treatment fit.
//!
//! Python supplies the outcome, adjustment columns, level labels and a small JSON declaration
//! (snapshot, adjustment names, level set, scale, reference, minimum level rows, pairs,
//! monotonicity direction, covariance kind); the dummy-coded regression, the sparse/absent-level
//! refusals, the full covariance, the Holm family, the monotonicity test, the identity digests,
//! the artifact and every refusal are Rust's. A refusal comes back as structured JSON for the
//! Python layer to raise as its own exception type; corruption and unknown versions raise
//! `CausalSerializationError`.

use crate::bridge::check_declared_size;
use antecedent::analysis::categorical_treatment::{
    CategoricalPosteriorDeclaration, CategoricalRowsRequest, CategoricalSpecWire,
    CategoricalTreatment, CategoricalTreatmentIdentity, CategoricalTreatmentRequest,
};
use antecedent::analysis::vector_treatment::AdjustmentColumnRequest;
use pyo3::prelude::*;

use crate::retained_program::{
    ConsumePayload, EvaluatePayload, Failed, Fitted, consume_outcome, declared_identity,
    evaluate_outcome, prepare_program, report_with_measurement,
};
use crate::{detach_catch, value_err, with_reason_code};

const FAMILY: &str = "categorical_treatment";
/// The `kind` of the Python `ExportedArtifact` that `CategoricalEffects.export` creates.
const FAMILY_KIND: &str = "categorical_treatment_v1";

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
    let declared: Declaration =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(declaration_json)?)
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

    let program = prepare_program(py, move |ctx| {
        CategoricalTreatment::prepare(request, rows, ctx).map_err(crate::py_err)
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
            let outcome = fitted
                .and_then(|done| match posterior {
                    Some(declaration) => done.with_posterior(declaration),
                    None => Ok(done),
                })
                .map_err(Failed::from)
                .map(|done| -> PyResult<Fitted> {
                    let exported = match done.export(artifact_id) {
                        Ok(bytes) => {
                            // The identity is every digest a consumer retains, the absent
                            // posterior declaration stated as `null`.
                            let mut identity = serde_json::to_value(done.identity())
                                .map_err(crate::value_err_display)?;
                            if let Some(map) = identity.as_object_mut() {
                                map.entry("posterior_declaration_id")
                                    .or_insert(serde_json::Value::Null);
                            }
                            Ok(crate::bridge::family_output(FAMILY_KIND, &identity, &bytes)?)
                        }
                        Err(error) => Err(Failed::from(error)),
                    };
                    Ok(Fitted { report: report_with_measurement(&done)?, exported })
                });
            evaluate_outcome(FAMILY, "fit", outcome)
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
    let expected: Option<CategoricalTreatmentIdentity> =
        declared_identity(expected_identity_json, FAMILY, "categorical treatment")?;
    let ctx = crate::measured_inference_api::context(0, memory_limit_bytes, None);
    let artifact = crate::bridge::family_input(artifact, FAMILY_KIND)?;
    detach_catch(py, move || {
        consume_outcome(
            FAMILY,
            CategoricalTreatment::consume_with(&artifact, expected.as_ref(), &ctx)
                .map(|done| report_with_measurement(&done))
                .map_err(Failed::from),
        )
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedCategoricalTreatment>()?;
    m.add_function(wrap_pyfunction!(prepare_categorical_treatment, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_categorical_treatment, m)?)?;
    m.add_function(wrap_pyfunction!(consume_categorical_treatment_artifact, m)?)?;
    Ok(())
}
