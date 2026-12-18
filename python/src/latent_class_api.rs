//! Bounded Python bridge for latent-class (finite mixture) regime effects.
//!
//! Python supplies the analysis columns and the declared configuration (class count, seed,
//! randomization declaration); the EM fit, the canonical class order, the label-aligned
//! bootstrap, the identity digests, the artifact and every refusal are Rust's. A refusal comes
//! back as structured JSON for the Python layer to raise as its own exception type; corruption
//! and unknown versions raise `CausalSerializationError`.

use crate::NumericColumn;
use crate::bridge::check_declared_size;
use antecedent::analysis::latent_class_effects::{
    LatentClassConfigWire, LatentClassDataWire, LatentClassEffects, LatentClassIdentity,
    LatentClassRequestWire,
};
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

use crate::retained_program::{
    ConsumePayload, EvaluatePayload, Failed, Fitted, consume_outcome, evaluate_run,
    prepare_program, report_with_measurement,
};
use crate::{detach_catch, value_err, with_reason_code};

const FAMILY: &str = "latent_class";
/// The family kind the Python exporter wraps the artifact under (`latent_class.py`).
const FAMILY_KIND: &str = "latent_class_effects_v1";

fn parse<T: serde::de::DeserializeOwned>(text: &str, what: &str) -> PyResult<T> {
    check_declared_size(text, "latent class")?;
    crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?).map_err(|e| {
        with_reason_code(
            value_err(format!("latent_class.invalid_request: {what}: {e}")),
            antecedent::reason::reason_code!("invalid_argument"),
        )
    })
}

/// The dataset a digest-bound artifact is consumed against: outcome, treatment, covariate names
/// and covariate columns.
type LatentClassColumns<'py> =
    (PyReadonlyArray1<'py, f64>, PyReadonlyArray1<'py, f64>, Vec<String>, Vec<NumericColumn<'py>>);

/// Fit the mixture on declared columns: `(report json, artifact bytes, refusal json)`; an export
/// over its byte budget returns the report and the refusal with no artifact.
#[pyfunction]
#[pyo3(signature = (outcome, treatment, covariates, covariate_names, config_json, artifact_id, *, digest_bound=false, memory_limit_bytes=None, cancel=None))]
fn evaluate_latent_class_effects(
    py: Python<'_>,
    outcome: PyReadonlyArray1<'_, f64>,
    treatment: PyReadonlyArray1<'_, f64>,
    covariates: Vec<NumericColumn<'_>>,
    covariate_names: Vec<String>,
    config_json: &str,
    artifact_id: &str,
    digest_bound: bool,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<EvaluatePayload> {
    prepare_latent_class_effects(
        py,
        outcome,
        treatment,
        covariates,
        covariate_names,
        config_json,
        artifact_id,
        digest_bound,
    )?
    .run(py, memory_limit_bytes, cancel)
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedLatentClassEffects {
    program: antecedent::analysis::latent_class_effects::PreparedLatentClassEffects,
    artifact_id: String,
    digest_bound: bool,
}

#[pyfunction]
#[pyo3(signature = (outcome, treatment, covariates, covariate_names, config_json, artifact_id, *, digest_bound=false))]
fn prepare_latent_class_effects(
    py: Python<'_>,
    outcome: PyReadonlyArray1<'_, f64>,
    treatment: PyReadonlyArray1<'_, f64>,
    covariates: Vec<NumericColumn<'_>>,
    covariate_names: Vec<String>,
    config_json: &str,
    artifact_id: &str,
    digest_bound: bool,
) -> PyResult<PreparedLatentClassEffects> {
    let config: LatentClassConfigWire = parse(config_json, "config")?;
    let lease_ctx = crate::execution_api::context(0);
    let _lease = crate::ingest::retain_copy_bytes(
        &lease_ctx,
        crate::ingest::f64_copy_bytes(&[outcome.len()?, treatment.len()?])
            .saturating_add(covariates.iter().map(NumericColumn::copy_bytes).sum()),
    )?;
    let request = LatentClassRequestWire {
        config,
        data: LatentClassDataWire {
            outcome: outcome.as_array().to_vec(),
            treatment: treatment.as_array().to_vec(),
            covariate_names,
            covariates: covariates
                .iter()
                .map(|c| c.to_vec("covariate"))
                .collect::<PyResult<_>>()?,
        },
    };
    let artifact_id = artifact_id.to_owned();

    let program = prepare_program(py, move |ctx| {
        LatentClassEffects::prepare(request, ctx).map_err(crate::py_err)
    })?;
    Ok(PreparedLatentClassEffects { program, artifact_id, digest_bound })
}

#[pymethods]
impl PreparedLatentClassEffects {
    #[pyo3(signature=(*,memory_limit_bytes=None, cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<EvaluatePayload> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        let artifact_id = self.artifact_id.as_str();
        let digest_bound = self.digest_bound;

        let ctx = crate::measured_inference_api::context(0, memory_limit_bytes, cancel);
        evaluate_run(py, ctx, FAMILY, "fit", &|ctx| {
            self.program.run(ctx).map_err(Failed::from).map(|done| -> PyResult<Fitted> {
                let report = report_with_measurement(&done)?;
                let exported = if digest_bound {
                    done.export_digest_bound(artifact_id)
                } else {
                    done.export(artifact_id)
                };
                let exported = match exported {
                    Ok(bytes) => {
                        let identity = serde_json::to_value(done.identity())
                            .map_err(crate::value_err_display)?;
                        Ok(crate::bridge::family_output(FAMILY_KIND, &identity, &bytes)?)
                    }
                    Err(error) => Err(Failed::from(error)),
                };
                Ok(Fitted { report, exported })
            })
        })
    }
}

/// Consume an artifact by refitting: `(report json, refusal json)`.
///
/// `expected_identity_json` is an identity the caller retained independently; a changed
/// configuration, dataset or result is refused against it.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity_json=None, *, memory_limit_bytes=None, cancel=None, data=None))]
fn consume_latent_class_artifact(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity_json: Option<String>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
    data: Option<LatentClassColumns<'_>>,
) -> PyResult<ConsumePayload> {
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let expected: Option<LatentClassIdentity> = match expected_identity_json {
        Some(text) => Some(parse(&text, "identity")?),
        None => None,
    };
    let ctx = crate::measured_inference_api::context(0, memory_limit_bytes, cancel);
    let _lease = match &data {
        Some((outcome, treatment, _, covariates)) => Some(crate::ingest::retain_copy_bytes(
            &ctx,
            crate::ingest::f64_copy_bytes(&[outcome.len()?, treatment.len()?])
                .saturating_add(covariates.iter().map(NumericColumn::copy_bytes).sum()),
        )?),
        None => None,
    };
    let data = data
        .map(|(outcome, treatment, covariate_names, covariates)| -> PyResult<LatentClassDataWire> {
            Ok(LatentClassDataWire {
                outcome: outcome.as_array().to_vec(),
                treatment: treatment.as_array().to_vec(),
                covariate_names,
                covariates: covariates
                    .iter()
                    .map(|c| c.to_vec("covariate"))
                    .collect::<PyResult<_>>()?,
            })
        })
        .transpose()?;
    let artifact = crate::bridge::family_input(artifact, FAMILY_KIND)?;
    let artifact = artifact.as_slice();
    detach_catch(py, move || {
        consume_outcome(
            FAMILY,
            LatentClassEffects::consume_with(artifact, expected.as_ref(), data.as_ref(), &ctx)
                .map(|done| report_with_measurement(&done))
                .map_err(Failed::from),
        )
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedLatentClassEffects>()?;
    m.add_function(wrap_pyfunction!(prepare_latent_class_effects, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_latent_class_effects, m)?)?;
    m.add_function(wrap_pyfunction!(consume_latent_class_artifact, m)?)
}
