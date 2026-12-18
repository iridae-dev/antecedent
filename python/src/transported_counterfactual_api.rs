//! Bounded Python bridge for the transported static path-specific counterfactual.
//!
//! Python builds the declaration (the additive-noise structural equations, the source and
//! target covariate laws, the selection diagram, the edge assignment, the declared premises and
//! the supplied evidence); the covariate-selected evaluation, the checked and declared
//! derivation, the artifact and every refusal, including the two-model non-recoverability
//! witness, are Rust's. A refusal comes back as structured JSON, retaining the witness and the
//! missing regime factors, for the Python layer to raise as its own exception type.

use crate::bridge::check_declared_size;
use antecedent::analysis::compiled_transported_counterfactual::TransportedCompileError;
use antecedent::analysis::transported_counterfactual::{
    TransportedCounterfactual, TransportedCounterfactualArtifactError,
    TransportedCounterfactualIdentity, TransportedCounterfactualRequestWire,
};
use pyo3::prelude::*;

use crate::{detach_catch, py_err, py_execution_context, value_err, with_reason_code};

use crate::retained_program::{ConsumePayload, EvaluatePayload, declared_identity};

/// The saved-study kind `ExportedArtifact` writes for a transported counterfactual
/// (`antecedent.transported_counterfactual`).
const FAMILY_KIND: &str = "transported_counterfactual_v1";

fn refusal_json(error: &TransportedCounterfactualArtifactError) -> PyResult<Option<String>> {
    let Some(refusal) = error.refusal() else {
        return Ok(None);
    };
    Ok(Some(
        serde_json::to_string(&refusal)
            .map_err(|cause| crate::serialization_err(cause.to_string()))?,
    ))
}

/// A non-refusal failure: a bound, or a corrupt / other-version artifact.
fn failure(error: &TransportedCounterfactualArtifactError) -> PyErr {
    match error {
        TransportedCounterfactualArtifactError::LimitsExceeded(what) => with_reason_code(
            value_err(format!("transported_counterfactual.limits_exceeded: {what}")),
            antecedent::reason::reason_code!("invalid_argument"),
        ),
        other => crate::serialization_err(other.to_string()),
    }
}

fn check_size(text: &str) -> PyResult<()> {
    check_declared_size(text, "transported counterfactual")
}

/// Evaluate the transported contrast and seal it through its compiled program
/// (`TransportedCounterfactual::compile`, support unit `structural.transported_path_specific`):
/// `(report json, artifact bytes, refusal json)`.
#[pyfunction]
fn evaluate_transported_counterfactual(
    py: Python<'_>,
    request_json: &str,
    artifact_id: &str,
) -> PyResult<EvaluatePayload> {
    check_size(request_json)?;
    let request: TransportedCounterfactualRequestWire =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(request_json)?).map_err(|e| {
            with_reason_code(
                value_err(format!("transported_counterfactual.invalid_request: {e}")),
                antecedent::reason::reason_code!("invalid_argument"),
            )
        })?;
    let artifact_id = artifact_id.to_owned();
    detach_catch(py, move || {
        let ctx = py_execution_context(0, crate::resolve_user_threads(None));
        match TransportedCounterfactual::compile(&request, &ctx) {
            Ok(compiled) => {
                let done = compiled.into_counterfactual();
                let bytes = done.export(&artifact_id).map_err(|e| failure(&e))?;
                let report = serde_json::to_value(done.report())
                    .map_err(|e| crate::serialization_err(e.to_string()))?;
                // The identity is the digests the report states, as the effect retains them.
                let bytes = crate::bridge::family_output(FAMILY_KIND, &report["identity"], &bytes)?;
                Ok((Some(report.to_string()), Some(bytes), None))
            }
            Err(TransportedCompileError::Evaluation(error)) => match refusal_json(&error)? {
                Some(json) => Ok((None, None, Some(json))),
                None => Err(failure(&error)),
            },
            Err(other) => Err(py_err(antecedent::CausalError::from(other))),
        }
    })
}

/// Consume an artifact by recomputing the contrast: `(report json, refusal json)`.
///
/// `expected_identity_json` is an identity the caller retained independently; a changed
/// premise, law, coefficient, selection or assignment is refused against it even when resealed.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity_json=None))]
fn consume_transported_counterfactual_artifact(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity_json: Option<String>,
) -> PyResult<ConsumePayload> {
    let expected: Option<TransportedCounterfactualIdentity> = declared_identity(
        expected_identity_json,
        "transported_counterfactual",
        "transported counterfactual",
    )?;
    let artifact = crate::bridge::family_input(artifact, FAMILY_KIND)?;
    detach_catch(py, move || {
        match TransportedCounterfactual::consume(&artifact, expected.as_ref()) {
            Ok(done) => {
                let report = serde_json::to_string(&done.report())
                    .map_err(|e| crate::serialization_err(e.to_string()))?;
                Ok((Some(report), None))
            }
            Err(error) => match refusal_json(&error)? {
                Some(json) => Ok((None, Some(json))),
                None => Err(failure(&error)),
            },
        }
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(evaluate_transported_counterfactual, m)?)?;
    m.add_function(wrap_pyfunction!(consume_transported_counterfactual_artifact, m)?)
}
