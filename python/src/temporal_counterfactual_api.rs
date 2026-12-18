//! Bounded Python bridge for the fixed-population temporal counterfactual and the closed
//! transported path-specific route.
//!
//! Python builds the declaration (graph, mechanism fit, factual unit histories, two named action
//! histories); abduction, action, prediction, the shared-abduction receipt, the artifact and
//! every refusal are Rust's. A refusal comes back as structured JSON, retaining the refusing
//! witness, for the Python layer to raise as its own exception type.

use std::collections::BTreeMap;

use antecedent::analysis::cross_world_execution::{StageStatus, TemporalExecutor, WorkCounters};
use antecedent::analysis::temporal_counterfactual::{
    GeneralTemporalCounterfactual, GeneralTemporalCounterfactualArtifactError,
    GeneralTemporalIdentity, GeneralTemporalRequestWire, PopulationRole, RegimeFactorKey,
    TemporalCounterfactual, TemporalCounterfactualArtifactError, TemporalCounterfactualIdentity,
    TemporalCounterfactualRequestWire, TransportedCounterfactualPrerequisites, execute_selective,
    transported_path_specific,
};
use pyo3::prelude::*;
use serde_json::json;

use crate::{
    CausalCancelledError, detach_catch, py_execution_context, value_err, with_reason_code,
};

use crate::retained_program::{ConsumePayload, EvaluatePayload, declared_identity};

fn refusal_json(error: &TemporalCounterfactualArtifactError) -> PyResult<Option<String>> {
    let Some(refusal) = error.refusal() else {
        return Ok(None);
    };
    Ok(Some(
        serde_json::to_string(&refusal)
            .map_err(|cause| crate::serialization_err(cause.to_string()))?,
    ))
}

/// A non-refusal failure: cancellation, a bound, or a corrupt / other-version artifact.
fn failure(error: &TemporalCounterfactualArtifactError) -> PyErr {
    match error {
        TemporalCounterfactualArtifactError::Cancelled => {
            CausalCancelledError::new_err("cancelled during temporal_counterfactual")
        }
        TemporalCounterfactualArtifactError::LimitsExceeded(what) => artifact_limit(what),
        other => crate::serialization_err(other.to_string()),
    }
}

/// An artifact the execution context's byte ceiling or memory limit does not admit:
/// `execution_resource_limit` with `temporal_counterfactual.execution_budget_exceeded`.
fn artifact_limit(what: &str) -> PyErr {
    let detail =
        antecedent::reason::reason_details::temporal_counterfactual::EXECUTION_BUDGET_EXCEEDED;
    crate::with_detail(
        with_reason_code(
            crate::CausalResourceError::new_err(format!(
                "{detail}: the artifact exceeds {what}; next attempt: raise the memory limit of \
                 the execution"
            )),
            antecedent::reason::reason_code!("execution_resource_limit"),
        ),
        Some(detail),
    )
}

fn check_size(text: &str) -> PyResult<()> {
    crate::bridge::check_declared_len_for(
        text.len(),
        "temporal counterfactual declaration",
        Some(
            antecedent::reason::reason_details::temporal_counterfactual::EXECUTION_BUDGET_EXCEEDED,
        ),
    )
}

/// The request text, admitted against the execution's memory limit under the family's own
/// refusal detail, then parsed under the execution's byte ceiling.
fn parse_request<T: serde::de::DeserializeOwned>(text: &str) -> PyResult<T> {
    check_size(text)?;
    crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?).map_err(|e| {
        with_reason_code(
            value_err(format!("temporal_counterfactual.invalid_request: {e}")),
            antecedent::reason::reason_code!("invalid_argument"),
        )
    })
}

/// Evaluate both action histories against one abduced history per unit:
/// `(report json, artifact bytes, refusal json)`.
#[pyfunction]
#[pyo3(signature = (request_json, artifact_id, *, seed=0))]
fn evaluate_temporal_counterfactual(
    py: Python<'_>,
    request_json: &str,
    artifact_id: &str,
    seed: u64,
) -> PyResult<EvaluatePayload> {
    prepare_temporal_counterfactual(py, request_json, artifact_id, seed)?.run(py)
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedTemporalCounterfactual {
    program: antecedent::analysis::temporal_counterfactual::PreparedTemporalCounterfactual,
    artifact_id: String,
    seed: u64,
}

#[pyfunction]
#[pyo3(signature = (request_json, artifact_id, *, seed=0))]
fn prepare_temporal_counterfactual(
    py: Python<'_>,
    request_json: &str,
    artifact_id: &str,
    seed: u64,
) -> PyResult<PreparedTemporalCounterfactual> {
    let request: TemporalCounterfactualRequestWire = parse_request(request_json)?;
    let artifact_id = artifact_id.to_owned();

    let ctx = crate::execution_api::context(0);
    let program = detach_catch(py, move || {
        TemporalCounterfactual::prepare(request, &ctx).map_err(crate::py_err)
    })?;
    Ok(PreparedTemporalCounterfactual { program, artifact_id, seed })
}

#[pymethods]
impl PreparedTemporalCounterfactual {
    fn run(&self, py: Python<'_>) -> PyResult<EvaluatePayload> {
        let artifact_id = self.artifact_id.as_str();
        let seed = self.seed;

        detach_catch(py, move || match self.program.run(&py_execution_context(seed, 1)) {
            Ok(done) => {
                let bytes = done.export(artifact_id).map_err(|e| failure(&e))?;
                let report = serde_json::to_value(done.report())
                    .map_err(|e| crate::serialization_err(e.to_string()))?;
                // The identity is the digests the report states, as the effect retains them.
                let bytes =
                    crate::bridge::family_output(TEMPORAL_KIND, &report["identity"], &bytes)?;
                Ok((Some(report.to_string()), Some(bytes), None))
            }
            Err(error) => match refusal_json(&error)? {
                Some(json) => Ok((None, None, Some(json))),
                None => Err(failure(&error)),
            },
        })
    }
}

/// The `kind` of the Python `ExportedArtifact` that `TemporalCounterfactualEffect.export` creates.
const TEMPORAL_KIND: &str = "temporal_counterfactual_v1";
/// The `kind` of the Python `ExportedArtifact` that `TemporalWorldsEffect.export` creates.
const GENERAL_KIND: &str = "temporal_counterfactual_general_v1";

/// Consume an artifact by replaying both worlds: `(report json, refusal json)`.
///
/// `expected_identity_json` is an identity the caller retained independently; a changed action
/// time, unit history, snapshot or mechanism fit is refused against it even when resealed.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity_json=None, *, seed=0))]
fn consume_temporal_counterfactual_artifact(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity_json: Option<String>,
    seed: u64,
) -> PyResult<ConsumePayload> {
    let expected: Option<TemporalCounterfactualIdentity> = declared_identity(
        expected_identity_json,
        "temporal_counterfactual",
        "temporal counterfactual",
    )?;
    let artifact = crate::bridge::family_input(artifact, TEMPORAL_KIND)?;
    detach_catch(py, move || {
        let ctx = py_execution_context(seed, 1);
        match TemporalCounterfactual::consume(&artifact, expected.as_ref(), &ctx) {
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

fn general_refusal_json(
    error: &GeneralTemporalCounterfactualArtifactError,
) -> PyResult<Option<String>> {
    let Some(refusal) = error.refusal() else {
        return Ok(None);
    };
    Ok(Some(
        serde_json::to_string(&refusal)
            .map_err(|cause| crate::serialization_err(cause.to_string()))?,
    ))
}

fn general_failure(error: &GeneralTemporalCounterfactualArtifactError) -> PyErr {
    match error {
        GeneralTemporalCounterfactualArtifactError::Cancelled => {
            CausalCancelledError::new_err("cancelled during temporal_counterfactual")
        }
        GeneralTemporalCounterfactualArtifactError::LimitsExceeded(what) => artifact_limit(what),
        other => crate::serialization_err(other.to_string()),
    }
}

/// Evaluate every named action history of any horizon against one abduced history per unit:
/// `(report json, artifact bytes, refusal json)`.
#[pyfunction]
#[pyo3(signature = (request_json, artifact_id, *, seed=0))]
fn evaluate_general_temporal_counterfactual(
    py: Python<'_>,
    request_json: &str,
    artifact_id: &str,
    seed: u64,
) -> PyResult<EvaluatePayload> {
    let request: GeneralTemporalRequestWire = parse_request(request_json)?;
    let artifact_id = artifact_id.to_owned();
    detach_catch(py, move || {
        let ctx = py_execution_context(seed, 1);
        // The compiled GeneralTemporalCounterfactual program, gated on its unit, evaluates
        // through the same kernel function the direct path called.
        let evaluated =
            match antecedent::Study::compile_general_temporal_counterfactual(request, &ctx) {
                Ok(compiled) => compiled.evaluate(&ctx),
                Err(antecedent::CausalError::Cancelled { .. }) => {
                    Err(GeneralTemporalCounterfactualArtifactError::Cancelled)
                }
                Err(error) => return Err(crate::py_err(error)),
            };
        match evaluated {
            Ok(done) => {
                let bytes = done.export(&artifact_id).map_err(|e| general_failure(&e))?;
                let report = serde_json::to_value(done.report())
                    .map_err(|e| crate::serialization_err(e.to_string()))?;
                let bytes =
                    crate::bridge::family_output(GENERAL_KIND, &report["identity"], &bytes)?;
                Ok((Some(report.to_string()), Some(bytes), None))
            }
            Err(error) => match general_refusal_json(&error)? {
                Some(json) => Ok((None, None, Some(json))),
                None => Err(general_failure(&error)),
            },
        }
    })
}

/// Consume a general artifact by replaying every world: `(report json, refusal json)`.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity_json=None, *, seed=0))]
fn consume_general_temporal_counterfactual_artifact(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity_json: Option<String>,
    seed: u64,
) -> PyResult<ConsumePayload> {
    let expected: Option<GeneralTemporalIdentity> = declared_identity(
        expected_identity_json,
        "temporal_counterfactual",
        "temporal counterfactual",
    )?;
    let artifact = crate::bridge::family_input(artifact, GENERAL_KIND)?;
    detach_catch(py, move || {
        let ctx = py_execution_context(seed, 1);
        match GeneralTemporalCounterfactual::consume(&artifact, expected.as_ref(), &ctx) {
            Ok(done) => {
                let report = serde_json::to_string(&done.report())
                    .map_err(|e| crate::serialization_err(e.to_string()))?;
                Ok((Some(report), None))
            }
            Err(error) => match general_refusal_json(&error)? {
                Some(json) => Ok((None, Some(json))),
                None => Err(general_failure(&error)),
            },
        }
    })
}

fn role_of(tag: &str) -> PyResult<PopulationRole> {
    match tag {
        "source" => Ok(PopulationRole::Source),
        "target" => Ok(PopulationRole::Target),
        other => Err(value_err(format!(
            "transported_counterfactual.invalid_factor: role must be \"source\" or \"target\", \
             got {other:?}"
        ))),
    }
}

/// The unsupported transported path-specific route: always the live refusal, as JSON.
///
/// Reports every missing prerequisite gate and every required regime factor absent from the
/// supplied evidence map. Nothing is evaluated whatever is supplied.
#[pyfunction]
fn transported_path_specific_refusal(
    transport_support: bool,
    fixed_population_support: bool,
    cross_population_assumptions: bool,
    required_factors: Vec<(String, String)>,
    supplied_factors: Vec<(String, String, String)>,
) -> PyResult<String> {
    let key = |(role, regime): &(String, String)| -> PyResult<RegimeFactorKey> {
        Ok(RegimeFactorKey { role: role_of(role)?, regime: regime.clone() })
    };
    let required = required_factors.iter().map(key).collect::<PyResult<Vec<_>>>()?;
    let mut supplied: BTreeMap<RegimeFactorKey, String> = BTreeMap::new();
    for (role, regime, evidence) in &supplied_factors {
        supplied.insert(key(&(role.clone(), regime.clone()))?, evidence.clone());
    }
    let prerequisites = TransportedCounterfactualPrerequisites {
        transport_support,
        fixed_population_support,
        cross_population_assumptions,
    };
    let refusal = match transported_path_specific(&prerequisites, &required, &supplied) {
        Err(refusal) => refusal,
        Ok(never) => match never {},
    };
    Ok(serde_json::json!({
        "code": refusal.refusal.code,
        "stage": refusal.refusal.stage,
        "detail": refusal.refusal.detail,
        "offending": refusal.refusal.offending,
        "expected": refusal.refusal.expected,
        "supplied": refusal.refusal.supplied,
        "remedy": refusal.refusal.remedy,
        "missing_gates": refusal.missing_gates.iter().map(|g| g.name()).collect::<Vec<_>>(),
        "missing_factors": refusal.missing_factors.iter().map(RegimeFactorKey::label).collect::<Vec<_>>(),
    })
    .to_string())
}

fn work_json(work: &WorkCounters) -> serde_json::Value {
    json!({
        "mechanism_fits": work.mechanism_fits,
        "abductions": work.abductions,
        "abduction_states_enumerated": work.abduction_states_enumerated,
        "abductions_reused": work.abductions_reused,
        "shared_draws": work.shared_draws,
        "world_predictions": work.world_predictions,
        "posterior_states_predicted": work.posterior_states_predicted,
        "summaries": work.summaries,
    })
}

/// A selective executor of the fixed-population temporal row that keeps its abductions between
/// requests, so a request that changes only the named action histories replays the retained
/// exogenous history instead of abducing again.
#[pyclass(name = "TemporalExecutorHandle")]
pub(crate) struct PyTemporalExecutor {
    inner: TemporalExecutor,
}

#[pymethods]
impl PyTemporalExecutor {
    #[new]
    fn new() -> Self {
        Self { inner: TemporalExecutor::new() }
    }

    /// Execute a request: `(json with the report, the stage receipts and the work of this
    /// execution, refusal json)`.
    #[pyo3(signature = (request_json, *, seed=0))]
    fn execute(
        &mut self,
        py: Python<'_>,
        request_json: &str,
        seed: u64,
    ) -> PyResult<(Option<String>, Option<String>)> {
        let request: TemporalCounterfactualRequestWire = parse_request(request_json)?;
        detach_catch(py, || {
            match execute_selective(&mut self.inner, &request, &py_execution_context(seed, 1)) {
                Ok(done) => {
                    let report = serde_json::to_value(&done.report)
                        .map_err(|e| crate::serialization_err(e.to_string()))?;
                    let stages: Vec<serde_json::Value> = done
                        .execution
                        .stages
                        .iter()
                        .map(|s| {
                            json!({
                                "stage": s.stage.name(),
                                "identity": s.identity,
                                "status": match s.status {
                                    StageStatus::Declared => "declared",
                                    StageStatus::Computed => "computed",
                                    StageStatus::Reused => "reused",
                                },
                            })
                        })
                        .collect();
                    Ok((
                        Some(
                            json!({
                                "report": report,
                                "stages": stages,
                                "work": work_json(&done.execution.work),
                            })
                            .to_string(),
                        ),
                        None,
                    ))
                }
                Err(error) => match refusal_json(&error)? {
                    Some(json) => Ok((None, Some(json))),
                    None => Err(failure(&error)),
                },
            }
        })
    }

    /// Number of abductions retained between requests.
    fn retained_len(&self) -> usize {
        self.inner.retained_len()
    }

    /// Cumulative observed work of successful executions, as JSON.
    fn counters(&self) -> String {
        work_json(&self.inner.counters()).to_string()
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedTemporalCounterfactual>()?;
    m.add_function(wrap_pyfunction!(prepare_temporal_counterfactual, m)?)?;
    m.add_class::<PyTemporalExecutor>()?;
    m.add_function(wrap_pyfunction!(evaluate_temporal_counterfactual, m)?)?;
    m.add_function(wrap_pyfunction!(consume_temporal_counterfactual_artifact, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_general_temporal_counterfactual, m)?)?;
    m.add_function(wrap_pyfunction!(consume_general_temporal_counterfactual_artifact, m)?)?;
    m.add_function(wrap_pyfunction!(transported_path_specific_refusal, m)?)
}
