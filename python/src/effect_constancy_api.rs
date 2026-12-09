//! Bounded Python bridge for the `EffectConstancy` test.
//!
//! Python builds the declaration (partitions, dependence, multiplicity family, level); the
//! frozen null, the shared-estimand check, the heterogeneity statistic, the Holm adjustment, the
//! identity digests, the artifact and every refusal are Rust's. A refusal comes back as
//! structured JSON for the Python layer to raise as its own exception type; corruption and
//! unknown versions raise `CausalSerializationError`.

use crate::bridge::{artifact_refusal_json, check_declared_size};
use antecedent::analysis::effect_constancy::{
    EffectConstancy, EffectConstancyArtifactError, EffectConstancyIdentity,
    EffectConstancyRequestWire,
};
use pyo3::prelude::*;

use crate::{detach_catch, value_err, with_reason_code};

/// Largest request / identity JSON accepted (a 1024-partition covariance is about 25 MB).
const MAX_JSON_BYTES: usize = crate::bridge::MAX_DATA_DECLARATION_BYTES;

type EvaluatePayload = (Option<String>, Option<Vec<u8>>, Option<String>);
type ConsumePayload = (Option<String>, Option<String>);

fn refusal_json(error: &EffectConstancyArtifactError, stage: &'static str) -> Option<String> {
    let offending = match error {
        EffectConstancyArtifactError::IdentityMismatch { field } => Some(*field),
        _ => None,
    };
    Some(artifact_refusal_json(stage, error.refusal()?, offending))
}

/// A non-refusal failure: a bound is a value error, everything else is a serialization error.
fn failure(error: &EffectConstancyArtifactError) -> PyErr {
    match error {
        EffectConstancyArtifactError::LimitsExceeded(what) => with_reason_code(
            value_err(format!("effect_constancy.limits_exceeded: {what}")),
            antecedent::reason::reason_code!("invalid_argument"),
        ),
        other => crate::serialization_err(other.to_string()),
    }
}

fn check_size(text: &str) -> PyResult<()> {
    check_declared_size(text, MAX_JSON_BYTES, "effect constancy")
}

/// The report as JSON with the measurement of the unit the result ran under, which Python reads.
fn report_with_measurement(done: &EffectConstancy) -> PyResult<String> {
    let mut report =
        serde_json::to_value(done.report()).map_err(|e| crate::serialization_err(e.to_string()))?;
    if let Some(object) = report.as_object_mut() {
        object.insert(
            "measurement".to_string(),
            crate::measurement_api::measurement_value(&done.measurement()),
        );
    }
    serde_json::to_string(&report).map_err(|e| crate::serialization_err(e.to_string()))
}

/// Run the test on a declared request: `(report json, artifact bytes, refusal json)`.
#[pyfunction]
fn evaluate_effect_constancy(
    py: Python<'_>,
    request_json: &str,
    artifact_id: &str,
) -> PyResult<EvaluatePayload> {
    check_size(request_json)?;
    let request: EffectConstancyRequestWire = serde_json::from_str(request_json)
        .map_err(|e| value_err(format!("effect_constancy.invalid_request: {e}")))?;
    let artifact_id = artifact_id.to_owned();
    detach_catch(py, move || match EffectConstancy::evaluate(&request) {
        Ok(done) => {
            let bytes = done.export(&artifact_id).map_err(|e| failure(&e))?;
            let report = report_with_measurement(&done)?;
            Ok((Some(report), Some(bytes), None))
        }
        Err(error) => match refusal_json(&error, "test") {
            Some(json) => Ok((None, None, Some(json))),
            None => Err(failure(&error)),
        },
    })
}

/// Consume an artifact by recomputation: `(report json, refusal json)`.
///
/// `expected_identity_json` is an identity the caller retained independently; a changed
/// partition identity, estimand, covariance, null or multiplicity family is refused against it.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity_json=None))]
fn consume_effect_constancy_artifact(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity_json: Option<String>,
) -> PyResult<ConsumePayload> {
    let expected: Option<EffectConstancyIdentity> = match expected_identity_json {
        Some(text) => {
            check_size(&text)?;
            Some(serde_json::from_str(&text).map_err(|e| {
                with_reason_code(
                    value_err(format!("effect_constancy.invalid_identity: {e}")),
                    antecedent::reason::reason_code!("invalid_argument"),
                )
            })?)
        }
        None => None,
    };
    detach_catch(py, move || match EffectConstancy::consume(artifact, expected.as_ref()) {
        Ok(done) => {
            let report = report_with_measurement(&done)?;
            Ok((Some(report), None))
        }
        Err(error) => match refusal_json(&error, "consume") {
            Some(json) => Ok((None, Some(json))),
            None => Err(failure(&error)),
        },
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(evaluate_effect_constancy, m)?)?;
    m.add_function(wrap_pyfunction!(consume_effect_constancy_artifact, m)?)
}
