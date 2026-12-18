//! Shared native machinery of the retained programs.
//!
//! A retained program compiles once, then executes on any seed and returns its result as
//! `(json, artifact bytes)`. The refusal translation, the family-prefixed malformed-query
//! error, the seeded run and the payload tail are the same for every such program, so
//! they live here as concrete bodies and each binding module keeps only its own query
//! construction and payload fields.
//!
//! The evaluate programs (fit or estimate, seal, consume) share one more layer: the payload
//! shapes, the reason-coded artifact refusal and failure translation, the report with its
//! measurement, the prepare call that builds its context before detaching, and the run and
//! consume tails. Each family states only its stage names and its own run and export calls.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::categorical_treatment::{
    CategoricalTreatment, CategoricalTreatmentArtifactError,
};
use antecedent::analysis::effect_constancy::{EffectConstancy, EffectConstancyArtifactError};
use antecedent::analysis::latent_class_effects::{LatentClassArtifactError, LatentClassEffects};
use antecedent::analysis::nonlinear_mediation::{
    NonlinearMediation, NonlinearMediationArtifactError,
};
use antecedent::analysis::vector_treatment::{VectorTreatment, VectorTreatmentArtifactError};
use antecedent::prelude::ExecutionContext;
use pyo3::prelude::*;

use crate::bridge::{artifact_refusal_json, check_declared_size};
use crate::{detach_catch, py_err, py_execution_context, value_err, with_reason_code};

/// `(report json, artifact bytes, refusal json)` of an evaluate program.
pub(crate) type EvaluatePayload = (Option<String>, Option<Vec<u8>>, Option<String>);

/// `(report json, refusal json)` of a consume call.
pub(crate) type ConsumePayload = (Option<String>, Option<String>);

/// The result of a retained program: its JSON and its exported artifact bytes.
pub(crate) type EffectPayload = (String, Vec<u8>);

/// A reason-coded facade error as its Python class: `invalid_argument` is the value
/// class, every other registered refusal the unsupported class, each with its
/// `reason_code`. An error with no runtime reason code keeps its generic conversion.
pub(crate) fn refused_facade(error: antecedent::CausalError) -> PyErr {
    let text = error.to_string();
    let Some((code, message)) = antecedent::reason::reason_code::split_prefix(&text) else {
        return py_err(error);
    };
    if !antecedent::reason::reason_code::is_runtime_refusal(code) {
        return py_err(error);
    }
    if code == "invalid_argument" {
        return crate::value_err_code(code, message);
    }
    crate::refusal(code, message)
}

/// A malformed call is the documented `<family>.invalid_query` detail under
/// `invalid_argument`, not a schema error.
pub(crate) fn invalid_query_in(family: &str, message: &dyn std::fmt::Display) -> PyErr {
    crate::with_reason_code(
        crate::value_err(format!("{family}.invalid_query: {message}")),
        "invalid_argument",
    )
}

/// The JSON and artifact bytes of a program result as the Python tuple.
pub(crate) fn effect_payload(json: &serde_json::Value, artifact: Vec<u8>) -> EffectPayload {
    (json.to_string(), artifact)
}

/// Execute a retained program on `seed` with a single-thread production context, off the
/// interpreter lock. The context carries no cancellation token.
pub(crate) fn run_seeded(
    py: Python<'_>,
    seed: u64,
    execute: &(dyn Fn(&ExecutionContext) -> PyResult<EffectPayload> + Sync),
) -> PyResult<EffectPayload> {
    let ctx = py_execution_context(seed, 1);
    detach_catch(py, move || execute(&ctx))
}

/// What the artifact error of an evaluate program exposes to the binding: its registered
/// refusal, the identity field a mismatch names, the limit a bound names and its text.
pub(crate) trait ArtifactFailure {
    fn refusal_parts(&self) -> Option<(&'static str, String, String)>;
    fn identity_field(&self) -> Option<&'static str>;
    fn limit(&self) -> Option<&'static str>;
    fn text(&self) -> String;
}

/// What a finished evaluate program exposes to the binding: its report and its measurement.
pub(crate) trait Reported {
    fn report_value(&self) -> serde_json::Result<serde_json::Value>;
    fn measurement_json(&self) -> serde_json::Value;
}

macro_rules! artifact_family {
    ($done:ty, $error:ty) => {
        impl ArtifactFailure for $error {
            fn refusal_parts(&self) -> Option<(&'static str, String, String)> {
                self.refusal()
            }
            fn identity_field(&self) -> Option<&'static str> {
                match self {
                    Self::IdentityMismatch { field } => Some(*field),
                    _ => None,
                }
            }
            fn limit(&self) -> Option<&'static str> {
                match self {
                    Self::LimitsExceeded(what) => Some(*what),
                    _ => None,
                }
            }
            fn text(&self) -> String {
                self.to_string()
            }
        }

        impl Reported for $done {
            fn report_value(&self) -> serde_json::Result<serde_json::Value> {
                serde_json::to_value(self.report())
            }
            fn measurement_json(&self) -> serde_json::Value {
                crate::measurement_api::measurement_value(&self.measurement())
            }
        }
    };
}

artifact_family!(VectorTreatment, VectorTreatmentArtifactError);
artifact_family!(EffectConstancy, EffectConstancyArtifactError);
artifact_family!(LatentClassEffects, LatentClassArtifactError);
artifact_family!(NonlinearMediation, NonlinearMediationArtifactError);
artifact_family!(CategoricalTreatment, CategoricalTreatmentArtifactError);

/// An artifact error of any evaluate program, kept behind the shared trait.
pub(crate) struct Failed(Box<dyn ArtifactFailure>);

impl<E: ArtifactFailure + 'static> From<E> for Failed {
    fn from(error: E) -> Self {
        Self(Box::new(error))
    }
}

impl Failed {
    /// The structured refusal JSON of this error at `stage`; `None` when it is not a refusal.
    fn refusal_json(&self, stage: &'static str) -> Option<String> {
        let offending = self.0.identity_field();
        Some(artifact_refusal_json(stage, self.0.refusal_parts()?, offending))
    }

    /// A non-refusal failure: a bound is a value error, everything else is a serialization
    /// error.
    pub(crate) fn failure(&self, family: &str) -> PyErr {
        match self.0.limit() {
            Some(what) => with_reason_code(
                value_err(format!("{family}.limits_exceeded: {what}")),
                antecedent::reason::reason_code!("invalid_argument"),
            ),
            None => crate::serialization_err(self.0.text()),
        }
    }
}

/// The report as JSON with the unit's measurement beside it; the artifact bytes are
/// untouched.
pub(crate) fn report_with_measurement(done: &dyn Reported) -> PyResult<String> {
    let mut report = done.report_value().map_err(|e| crate::serialization_err(e.to_string()))?;
    if let Some(map) = report.as_object_mut() {
        map.insert("measurement".to_owned(), done.measurement_json());
    }
    serde_json::to_string(&report).map_err(|e| crate::serialization_err(e.to_string()))
}

/// A completed evaluate program: its report and the outcome of sealing it.
pub(crate) struct Fitted {
    pub(crate) report: String,
    pub(crate) exported: Result<Vec<u8>, Failed>,
}

/// The payload of an evaluate program from its outcome. A refused fit returns the refusal at
/// `fit_stage`; an export over its byte budget refuses on its own, so the fit is complete and
/// its report returns with the refusal in place of the artifact. A non-refusal error is the
/// family's failure.
pub(crate) fn evaluate_outcome(
    family: &str,
    fit_stage: &'static str,
    outcome: Result<PyResult<Fitted>, Failed>,
) -> PyResult<EvaluatePayload> {
    match outcome {
        Ok(fitted) => {
            let Fitted { report, exported } = fitted?;
            match exported {
                Ok(bytes) => Ok((Some(report), Some(bytes), None)),
                Err(error) => match error.refusal_json("export") {
                    Some(json) => Ok((Some(report), None, Some(json))),
                    None => Err(error.failure(family)),
                },
            }
        }
        Err(error) => match error.refusal_json(fit_stage) {
            Some(json) => Ok((None, None, Some(json))),
            None => Err(error.failure(family)),
        },
    }
}

/// Run an evaluate program under `ctx` off the interpreter lock. The context is built by the
/// caller on the calling thread: the execution's policy is thread-local.
pub(crate) fn evaluate_run(
    py: Python<'_>,
    ctx: ExecutionContext,
    family: &'static str,
    fit_stage: &'static str,
    run: &(dyn Fn(&ExecutionContext) -> Result<PyResult<Fitted>, Failed> + Sync),
) -> PyResult<EvaluatePayload> {
    detach_catch(py, move || evaluate_outcome(family, fit_stage, run(&ctx)))
}

/// The payload of a consume call from its outcome: the report, or the refusal at `consume`.
pub(crate) fn consume_outcome(
    family: &str,
    outcome: Result<PyResult<String>, Failed>,
) -> PyResult<ConsumePayload> {
    match outcome {
        Ok(report) => Ok((Some(report?), None)),
        Err(error) => match error.refusal_json("consume") {
            Some(json) => Ok((None, Some(json))),
            None => Err(error.failure(family)),
        },
    }
}

/// Prepare a program off the interpreter lock. The context is built on the calling thread
/// before detaching: the execution's policy is thread-local.
pub(crate) fn prepare_program<P: Send>(
    py: Python<'_>,
    prepare: impl FnOnce(&ExecutionContext) -> PyResult<P> + Send,
) -> PyResult<P> {
    let ctx = crate::execution_api::context(0);
    detach_catch(py, move || prepare(&ctx))
}

/// The identity a caller retained independently, parsed under the declared-size bound; a
/// malformed one is `<family>.invalid_identity` under `invalid_argument`.
pub(crate) fn declared_identity<T: serde::de::DeserializeOwned>(
    text: Option<String>,
    family: &str,
    noun: &str,
) -> PyResult<Option<T>> {
    let Some(text) = text else {
        return Ok(None);
    };
    check_declared_size(&text, noun)?;
    crate::bridge::from_str_bounded(crate::bridge::admit_text(&text)?).map(Some).map_err(|e| {
        with_reason_code(
            value_err(format!("{family}.invalid_identity: {e}")),
            antecedent::reason::reason_code!("invalid_argument"),
        )
    })
}
