//! Bounded Python bridge for nonlinear continuous-mediator mediation.
//!
//! Python supplies the analysis columns, the declared premises and the configuration; the
//! estimand check, the premise refusals, the Gauss-Hermite integration with its `n` versus `2n`
//! error, the seeded bootstrap, the identity digests, the artifact and every refusal are Rust's.
//! A refusal comes back as structured JSON for the Python layer to raise as its own exception
//! type; corruption and unknown versions raise `CausalSerializationError`.

use crate::NumericColumn;
use crate::bridge::check_declared_size;
use antecedent::analysis::nonlinear_mediation::{
    MediationConfigWire, MediationDataWire, MediationPremisesWire, NonlinearMediation,
    NonlinearMediationIdentity, NonlinearMediationRequestWire,
};
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

use crate::retained_program::{
    ConsumePayload, EvaluatePayload, Failed, Fitted, consume_outcome, evaluate_run,
    prepare_program, report_with_measurement,
};
use crate::{detach_catch, value_err, with_reason_code};

const FAMILY: &str = "nonlinear_mediation";
/// The saved-study kind of a nonlinear mediation artifact.
const FAMILY_KIND: &str = "nonlinear_mediation_v1";

fn check_size(text: &str) -> PyResult<()> {
    check_declared_size(text, "nonlinear mediation")
}

fn parse<T: serde::de::DeserializeOwned>(text: &str, what: &str) -> PyResult<T> {
    check_size(text)?;
    crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?).map_err(|e| {
        with_reason_code(
            value_err(format!("nonlinear_mediation.invalid_request: {what}: {e}")),
            antecedent::reason::reason_code!("invalid_argument"),
        )
    })
}

/// The dataset a digest-bound artifact is consumed against: treatment, mediator, outcome,
/// covariate names and covariate columns.
type MediationColumns<'py> = (
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    Vec<String>,
    Vec<NumericColumn<'py>>,
);

/// Estimate the natural effects on declared columns:
/// `(report json, artifact bytes, refusal json)`; an export over its byte budget returns the report
/// and the refusal with no artifact.
#[pyfunction]
#[pyo3(signature = (
    treatment,
    mediator,
    outcome,
    covariates,
    covariate_names,
    premises_json,
    config_json,
    artifact_id,
    *,
    digest_bound=false,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "the declared columns and declarations are the request"
)]
fn evaluate_nonlinear_mediation(
    py: Python<'_>,
    treatment: PyReadonlyArray1<'_, f64>,
    mediator: PyReadonlyArray1<'_, f64>,
    outcome: PyReadonlyArray1<'_, f64>,
    covariates: Vec<NumericColumn<'_>>,
    covariate_names: Vec<String>,
    premises_json: &str,
    config_json: &str,
    artifact_id: &str,
    digest_bound: bool,
) -> PyResult<EvaluatePayload> {
    prepare_nonlinear_mediation(
        py,
        treatment,
        mediator,
        outcome,
        covariates,
        covariate_names,
        premises_json,
        config_json,
        artifact_id,
        digest_bound,
    )?
    .run(py)
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedNonlinearMediation {
    program: antecedent::analysis::nonlinear_mediation::PreparedNonlinearMediation,
    artifact_id: String,
    digest_bound: bool,
}

#[pyfunction]
#[pyo3(signature = (
    treatment,
    mediator,
    outcome,
    covariates,
    covariate_names,
    premises_json,
    config_json,
    artifact_id,
    *,
    digest_bound=false,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "the declared columns and declarations are the request"
)]
fn prepare_nonlinear_mediation(
    py: Python<'_>,
    treatment: PyReadonlyArray1<'_, f64>,
    mediator: PyReadonlyArray1<'_, f64>,
    outcome: PyReadonlyArray1<'_, f64>,
    covariates: Vec<NumericColumn<'_>>,
    covariate_names: Vec<String>,
    premises_json: &str,
    config_json: &str,
    artifact_id: &str,
    digest_bound: bool,
) -> PyResult<PreparedNonlinearMediation> {
    let premises: MediationPremisesWire = parse(premises_json, "premises")?;
    let config: MediationConfigWire = parse(config_json, "config")?;
    let lease_ctx = crate::execution_api::context(0);
    let _lease = crate::ingest::retain_copy_bytes(
        &lease_ctx,
        crate::ingest::f64_copy_bytes(&[treatment.len()?, mediator.len()?, outcome.len()?])
            .saturating_add(covariates.iter().map(NumericColumn::copy_bytes).sum()),
    )?;
    let request = NonlinearMediationRequestWire {
        premises,
        config,
        data: MediationDataWire {
            treatment: treatment.as_array().to_vec(),
            mediator: mediator.as_array().to_vec(),
            outcome: outcome.as_array().to_vec(),
            covariate_names,
            covariates: covariates
                .iter()
                .map(|c| c.to_vec("covariate"))
                .collect::<PyResult<_>>()?,
        },
    };
    let artifact_id = artifact_id.to_owned();

    let program = prepare_program(py, move |ctx| {
        NonlinearMediation::prepare(request, ctx).map_err(crate::py_err)
    })?;
    Ok(PreparedNonlinearMediation { program, artifact_id, digest_bound })
}

#[pymethods]
impl PreparedNonlinearMediation {
    fn run(&self, py: Python<'_>) -> PyResult<EvaluatePayload> {
        let artifact_id = self.artifact_id.as_str();
        let digest_bound = self.digest_bound;

        // Built on the calling thread: the Execution's policy is thread-local. The bootstrap seed
        // is the request's own declared seed.
        let ctx = crate::execution_api::context(0);
        evaluate_run(py, ctx, FAMILY, "estimate", &|ctx| {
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

/// Consume an artifact by re-estimation: `(report json, refusal json)`.
///
/// `expected_identity_json` is an identity the caller retained independently; a changed
/// premise, configuration, dataset or result is refused against it.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity_json=None, *, memory_limit_bytes=None, data=None))]
fn consume_nonlinear_mediation_artifact(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity_json: Option<String>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
    data: Option<MediationColumns<'_>>,
) -> PyResult<ConsumePayload> {
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let expected: Option<NonlinearMediationIdentity> = match expected_identity_json {
        Some(text) => Some(parse(&text, "identity")?),
        None => None,
    };
    let ctx = crate::measured_inference_api::context(0, memory_limit_bytes, None);
    let _lease = match &data {
        Some((treatment, mediator, outcome, _, covariates)) => {
            Some(crate::ingest::retain_copy_bytes(
                &ctx,
                crate::ingest::f64_copy_bytes(&[treatment.len()?, mediator.len()?, outcome.len()?])
                    .saturating_add(covariates.iter().map(NumericColumn::copy_bytes).sum()),
            )?)
        }
        None => None,
    };
    let data = data
        .map(
            |(treatment, mediator, outcome, covariate_names, covariates)| -> PyResult<MediationDataWire> {
                Ok(MediationDataWire {
                    treatment: treatment.as_array().to_vec(),
                    mediator: mediator.as_array().to_vec(),
                    outcome: outcome.as_array().to_vec(),
                    covariate_names,
                    covariates: covariates
                        .iter()
                        .map(|c| c.to_vec("covariate"))
                        .collect::<PyResult<_>>()?,
                })
            },
        )
        .transpose()?;
    let artifact = crate::bridge::family_input(artifact, FAMILY_KIND)?;
    let artifact = artifact.as_slice();
    detach_catch(py, move || {
        consume_outcome(
            FAMILY,
            NonlinearMediation::consume_with(artifact, expected.as_ref(), data.as_ref(), &ctx)
                .map(|done| -> PyResult<String> {
                    let mut report = serde_json::to_value(done.report())
                        .map_err(|e| crate::serialization_err(e.to_string()))?;
                    #[allow(deprecated, reason = "the interval slots stay readable until 4.0")]
                    let slots = done.artifact().current_interval_calibration();
                    report["current_interval_calibration"] = serde_json::to_value(slots)
                        .map_err(|e| crate::serialization_err(e.to_string()))?;
                    report["measurement"] =
                        crate::measurement_api::measurement_value(&done.measurement());
                    serde_json::to_string(&report)
                        .map_err(|e| crate::serialization_err(e.to_string()))
                })
                .map_err(Failed::from),
        )
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedNonlinearMediation>()?;
    m.add_function(wrap_pyfunction!(prepare_nonlinear_mediation, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_nonlinear_mediation, m)?)?;
    m.add_function(wrap_pyfunction!(consume_nonlinear_mediation_artifact, m)?)
}
