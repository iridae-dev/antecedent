//! Bounded Python bridge for the `EffectConstancy` test.
//!
//! Python builds the declaration (partitions, dependence, multiplicity family, level); the
//! frozen null, the shared-estimand check, the heterogeneity statistic, the Holm adjustment, the
//! identity digests, the artifact and every refusal are Rust's. A refusal comes back as
//! structured JSON for the Python layer to raise as its own exception type; corruption and
//! unknown versions raise `CausalSerializationError`.

use crate::bridge::check_declared_size;
use antecedent::analysis::effect_constancy::{
    EffectConstancy, EffectConstancyIdentity, EffectConstancyRequestWire,
};
use pyo3::prelude::*;

use crate::retained_program::{
    ConsumePayload, EvaluatePayload, Failed, Fitted, consume_outcome, declared_identity,
    evaluate_run, prepare_program, report_with_measurement,
};
use crate::value_err;

const FAMILY: &str = "effect_constancy";
/// The `kind` an effect-constancy result is saved under.
const FAMILY_KIND: &str = "effect_constancy_v1";

fn check_size(text: &str) -> PyResult<()> {
    check_declared_size(text, "effect constancy")
}

/// Run the test on a declared request: `(report json, artifact bytes, refusal json)`.
#[pyfunction]
fn evaluate_effect_constancy(
    py: Python<'_>,
    request_json: &str,
    artifact_id: &str,
) -> PyResult<EvaluatePayload> {
    prepare_effect_constancy(py, request_json, artifact_id)?.run(py)
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedEffectConstancy {
    program: antecedent::analysis::effect_constancy::PreparedEffectConstancy,
    artifact_id: String,
}

#[pyfunction]
fn prepare_effect_constancy(
    py: Python<'_>,
    request_json: &str,
    artifact_id: &str,
) -> PyResult<PreparedEffectConstancy> {
    check_size(request_json)?;
    let request: EffectConstancyRequestWire =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(request_json)?)
            .map_err(|e| value_err(format!("effect_constancy.invalid_request: {e}")))?;
    let artifact_id = artifact_id.to_owned();

    let program = prepare_program(py, move |ctx| {
        EffectConstancy::prepare(request, ctx).map_err(crate::py_err)
    })?;
    Ok(PreparedEffectConstancy { program, artifact_id })
}

#[pymethods]
impl PreparedEffectConstancy {
    fn run(&self, py: Python<'_>) -> PyResult<EvaluatePayload> {
        let artifact_id = self.artifact_id.as_str();

        // The caller's execution policy is thread-local: build the context before detaching.
        let ctx = crate::execution_api::context(0);
        evaluate_run(py, ctx, FAMILY, "test", &|ctx| {
            self.program.run(ctx).map_err(Failed::from).map(|done| -> PyResult<Fitted> {
                // An export that fails is raised, never returned as a refusal.
                let bytes =
                    done.export(artifact_id).map_err(|e| Failed::from(e).failure(FAMILY))?;
                let identity = serde_json::to_value(done.identity())
                    .map_err(|e| crate::serialization_err(e.to_string()))?;
                let bytes = crate::bridge::family_output(FAMILY_KIND, &identity, &bytes)?;
                let report = report_with_measurement(&done)?;
                Ok(Fitted { report, exported: Ok(bytes) })
            })
        })
    }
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
    let expected: Option<EffectConstancyIdentity> =
        declared_identity(expected_identity_json, FAMILY, "effect constancy")?;
    let artifact = crate::bridge::family_input(artifact, FAMILY_KIND)?;
    crate::detach_catch(py, move || {
        consume_outcome(
            FAMILY,
            EffectConstancy::consume(&artifact, expected.as_ref())
                .map(|done| report_with_measurement(&done))
                .map_err(Failed::from),
        )
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedEffectConstancy>()?;
    m.add_function(wrap_pyfunction!(prepare_effect_constancy, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_effect_constancy, m)?)?;
    m.add_function(wrap_pyfunction!(consume_effect_constancy_artifact, m)?)
}
