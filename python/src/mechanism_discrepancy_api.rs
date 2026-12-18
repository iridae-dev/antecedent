//! Python bridge of the source-target mechanism discrepancy diagnostic.
//!
//! Python declares the two populations (a measurement contract and either raw rows or summary
//! statistics); the OLS fits, the Wald statistic, the p-value, the Holm breakdown, the minimal
//! detectable differences, the artifact, its identity digests and every refusal are Rust's. A
//! refusal comes back as structured JSON (`code`, `detail`, `message`) for the Python layer to
//! raise as its own typed exception. Non-rejection never certifies invariance and the test's
//! Type I error and power are `not_measured`.
use crate::bridge::RefusalJson;
use crate::detach_catch;
use antecedent::analysis::mechanism_discrepancy::{
    MechanismDiscrepancyArtifact, MechanismDiscrepancyIdentity, MechanismDiscrepancyRefusal,
    MechanismDiscrepancyRequestWire, MechanismMeasurement, ParentSpec, PopulationSample,
    PreparedMechanismDiscrepancy, consume_mechanism_discrepancy, summarize_sample,
};
use antecedent::reason::reason_code;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::json;

const STAGE: &str = "mechanism_discrepancy";
/// The `kind` a mechanism discrepancy result is saved under.
const FAMILY_KIND: &str = "mechanism_discrepancy_v1";

fn refusal_json(refusal: &MechanismDiscrepancyRefusal) -> String {
    RefusalJson::new(refusal.code, STAGE, &refusal.detail, &refusal.message).json()
}

fn invalid_json(detail: &str, message: &str) -> String {
    RefusalJson::new(reason_code!("invalid_argument"), STAGE, detail, message).json()
}

/// The artifact's report as JSON with the measurement of the unit the diagnostic runs under,
/// which Python reads beside the measurement protocol the report carries as `protocol`.
fn report_with_measurement(
    artifact: &MechanismDiscrepancyArtifact,
) -> Result<String, serde_json::Error> {
    let mut report = serde_json::to_value(artifact.report())?;
    if let Some(object) = report.as_object_mut() {
        object.insert(
            "measurement".to_owned(),
            crate::measurement_api::measurement_value(&artifact.measurement()),
        );
    }
    serde_json::to_string(&report)
}

/// Sufficient statistics (`n`, `X'X`, `X'y`, `y'y`) of one population's raw rows; returns the
/// summary JSON or a structured refusal.
#[pyfunction]
#[pyo3(signature = (
    label, node, node_unit, parents, protocol_id, outcome, parent_values
))]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
fn mechanism_discrepancy_summarize(
    py: Python<'_>,
    label: String,
    node: String,
    node_unit: String,
    parents: Vec<(String, String)>,
    protocol_id: String,
    outcome: Vec<f64>,
    parent_values: Vec<Vec<f64>>,
) -> PyResult<(Option<String>, Option<String>)> {
    let sample = PopulationSample {
        label,
        measurement: MechanismMeasurement {
            node,
            node_unit,
            parents: parents.into_iter().map(|(name, unit)| ParentSpec { name, unit }).collect(),
            protocol_id,
        },
        outcome,
        parent_values,
        unit_ids: Vec::new(),
    };
    detach_catch(py, move || {
        Ok(match summarize_sample(&sample) {
            Ok(summary) => (
                Some(
                    json!({
                        "n": summary.n,
                        "xtx": summary.xtx,
                        "xty": summary.xty,
                        "yty": summary.yty,
                    })
                    .to_string(),
                ),
                None,
            ),
            Err(error) => {
                (None, Some(refusal_json(&MechanismDiscrepancyRefusal::from_estimation(&error))))
            }
        })
    })
}

type Diagnostic<'py> = (Option<String>, Option<Bound<'py, PyBytes>>, Option<String>);

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedDiscrepancy {
    program: PreparedMechanismDiscrepancy,
    artifact_id: String,
}

#[pymethods]
impl PreparedDiscrepancy {
    fn run<'py>(&self, py: Python<'py>) -> PyResult<Diagnostic<'py>> {
        let ctx = crate::execution_api::context(0);
        let (report, bytes, refusal) = detach_catch(py, || {
            let artifact = match self.program.run(&ctx) {
                Ok(artifact) => artifact,
                Err(error) => {
                    return Ok((
                        None,
                        None,
                        Some(refusal_json(&MechanismDiscrepancyRefusal::from_artifact_error(
                            &error,
                        ))),
                    ));
                }
            };
            let report = report_with_measurement(&artifact);
            let invalid = |why: String| {
                invalid_json(
                    antecedent::reason::reason_details::mechanism_discrepancy::INVALID_ARTIFACT,
                    &why,
                )
            };
            let sealed = match artifact.to_bytes(&self.artifact_id) {
                Err(error) => {
                    Err(refusal_json(&MechanismDiscrepancyRefusal::from_artifact_error(&error)))
                }
                // The container's family identity is the identity digests the consumer retains.
                Ok(bytes) => serde_json::to_value(artifact.identity())
                    .map_err(|error| invalid(error.to_string()))
                    .and_then(|identity| {
                        crate::bridge::family_output_io(FAMILY_KIND, &identity, &bytes)
                            .map_err(|error| invalid(error.to_string()))
                    }),
            };
            Ok(match (report, sealed) {
                (Ok(report), Ok(bytes)) => (Some(report), Some(bytes), None),
                (_, Err(refusal)) => (None, None, Some(refusal)),
                (Err(error), _) => (
                    None,
                    None,
                    Some(invalid_json(
                        antecedent::reason::reason_details::mechanism_discrepancy::INVALID_ARTIFACT,
                        &error.to_string(),
                    )),
                ),
            })
        })?;
        Ok((report, bytes.map(|bytes| PyBytes::new(py, &bytes)), refusal))
    }
}

#[pyfunction]
fn mechanism_discrepancy_prepare(
    py: Python<'_>,
    request_json: &str,
    source_ids: Vec<String>,
    target_ids: Vec<String>,
    artifact_id: &str,
) -> PyResult<(Option<PreparedDiscrepancy>, Option<String>)> {
    let request: MechanismDiscrepancyRequestWire =
        match crate::bridge::from_str_bounded(crate::bridge::admit_text(request_json)?) {
            Ok(request) => request,
            Err(error) => {
                return Ok((
                    None,
                    Some(invalid_json(
                        antecedent::reason::reason_details::mechanism_discrepancy::INVALID_REQUEST,
                        &error.to_string(),
                    )),
                ));
            }
        };
    let prepared = detach_catch(py, move || {
        Ok(PreparedMechanismDiscrepancy::new(request, &source_ids, &target_ids))
    })?;
    Ok(match prepared {
        Ok(program) => {
            (Some(PreparedDiscrepancy { program, artifact_id: artifact_id.to_owned() }), None)
        }
        Err(error) => {
            (None, Some(refusal_json(&MechanismDiscrepancyRefusal::from_artifact_error(&error))))
        }
    })
}

/// Run and seal the diagnostic of a declared request; returns the report JSON and the artifact
/// bytes, or a structured refusal.
#[pyfunction]
#[pyo3(signature = (request_json, source_ids, target_ids, artifact_id))]
#[doc(hidden)]
fn mechanism_discrepancy_run<'py>(
    py: Python<'py>,
    request_json: &str,
    source_ids: Vec<String>,
    target_ids: Vec<String>,
    artifact_id: &str,
) -> PyResult<Diagnostic<'py>> {
    match mechanism_discrepancy_prepare(py, request_json, source_ids, target_ids, artifact_id)? {
        (Some(program), _) => program.run(py),
        (None, refusal) => Ok((None, None, refusal)),
    }
}

/// Consume artifact bytes by recomputation; returns the report JSON or a structured refusal.
#[pyfunction]
#[pyo3(signature = (data, expected_identity_json=None))]
#[doc(hidden)]
fn mechanism_discrepancy_consume(
    py: Python<'_>,
    data: &[u8],
    expected_identity_json: Option<&str>,
) -> PyResult<(Option<String>, Option<String>)> {
    crate::bridge::check_declared_len(data.len(), "mechanism discrepancy artifact")?;
    let expected: Option<MechanismDiscrepancyIdentity> = match expected_identity_json {
        Some(text) => match crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?) {
            Ok(identity) => Some(identity),
            Err(error) => {
                return Ok((
                    None,
                    Some(invalid_json(
                        antecedent::reason::reason_details::mechanism_discrepancy::INVALID_IDENTITY,
                        &error.to_string(),
                    )),
                ));
            }
        },
        None => None,
    };
    let data = match crate::bridge::family_input_io(data, FAMILY_KIND) {
        Ok(family) => family,
        Err(error) => {
            return Ok((
                None,
                Some(invalid_json(
                    antecedent::reason::reason_details::mechanism_discrepancy::INVALID_ARTIFACT,
                    &error.to_string(),
                )),
            ));
        }
    };
    detach_catch(py, move || {
        Ok(match consume_mechanism_discrepancy(&data, expected.as_ref()) {
            Ok(artifact) => match report_with_measurement(&artifact) {
                Ok(report) => (Some(report), None),
                Err(error) => (
                    None,
                    Some(invalid_json(
                        antecedent::reason::reason_details::mechanism_discrepancy::INVALID_ARTIFACT,
                        &error.to_string(),
                    )),
                ),
            },
            Err(error) => (
                None,
                Some(refusal_json(&MechanismDiscrepancyRefusal::from_artifact_error(&error))),
            ),
        })
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(mechanism_discrepancy_summarize, module)?)?;
    module.add_class::<PreparedDiscrepancy>()?;
    module.add_function(wrap_pyfunction!(mechanism_discrepancy_prepare, module)?)?;
    module.add_function(wrap_pyfunction!(mechanism_discrepancy_run, module)?)?;
    module.add_function(wrap_pyfunction!(mechanism_discrepancy_consume, module)?)?;
    Ok(())
}
