//! Python bridge for inference from repeated categorical choices.
//!
//! Python declares the retained choice study (frame, respondents, retained sources, looks and
//! stopping rule) as the wire declaration, and asks for one route at a time. The contract checks,
//! the evidence ledger's overlap judgement, the paradigm gate, every number, the exported
//! artifacts and every refusal are Rust's; a refusal comes back as structured JSON for the Python
//! layer to raise as a typed exception. Every result is point-only and calibration is `not_measured`.

use antecedent::analysis::choice_inference::{
    ChoiceInferenceRefusal, ChoiceInferenceSession, ChoiceKernel, ChoiceRequest, StudyCandidate,
    consume_choice_inference_result_artifact, retained_source_from_artifact,
};
use antecedent::analysis::design_planning_programs::{
    ChoicePosterior, CompiledChoiceStudyRanking, HierarchicalChoicePrior, TerminalError,
    compile_choice_study_ranking,
};
use antecedent::io::choice_inference_result_artifact::{
    ChoiceDeclarationWire, ChoiceInferenceResultArtifact, ChoiceSpecWire, declaration_from_wire,
    spec_from_wire,
};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::{Value as Json, json};

use crate::adaptive_inference_api::status_json;
use crate::measurement_model_api::{list, member, object, parse, real, reals, small, text};
use crate::transport_common::execution_context;

type Refused<T> = (Option<T>, Option<String>);

/// The saved-study kind `ExportedArtifact` writes for a choice-inference result
/// (`antecedent.choice_inference`).
const FAMILY_KIND: &str = "choice_inference_result_v1";

/// The result artifact a study container holds, or the refusal of a container that holds none.
fn open_result(artifact: &[u8]) -> Result<Vec<u8>, ChoiceInferenceRefusal> {
    crate::bridge::family_input_io(artifact, FAMILY_KIND).map_err(|error| {
        let code = match &error {
            antecedent::io::IoError::Refused { code, .. } => *code,
            _ => antecedent::reason::reason_code!("invalid_argument"),
        };
        ChoiceInferenceRefusal {
            code,
            detail: "choice_inference.input_invalid".to_owned(),
            message: error.to_string(),
        }
    })
}

mod compiled;
fn refusal_value(refusal: &ChoiceInferenceRefusal) -> Json {
    crate::bridge::compact_refusal_value(
        refusal.code,
        "choice_inference",
        &refusal.detail,
        &refusal.message,
        None,
        None,
    )
}

fn refused<T>(refusal: &ChoiceInferenceRefusal) -> Refused<T> {
    (None, Some(refusal_value(refusal).to_string()))
}

fn request_of(value: &Json) -> PyResult<ChoiceRequest> {
    let wire: ChoiceSpecWire = serde_json::from_value(value.clone())
        .map_err(|error| crate::value_err(format!("invalid choice request: {error}")))?;
    spec_from_wire(&wire).map_err(|error| crate::value_err(error.to_string()))
}

fn kernel_of(value: &Json) -> PyResult<ChoiceKernel> {
    let map = object(value, "kernel")?;
    Ok(match text(map, "kind")?.as_str() {
        "fixed" => ChoiceKernel::Fixed { theta: reals(map, "shares")? },
        "prior_predictive" => ChoiceKernel::PriorPredictive { alpha: reals(map, "alpha")? },
        other => return Err(crate::value_err(format!("unknown kernel `{other}`"))),
    })
}

fn candidates_of(value: &Json) -> PyResult<Vec<StudyCandidate>> {
    let map = object(value, "ranking")?;
    list(map, "candidates")?
        .iter()
        .map(|c| {
            let m = object(c, "candidate")?;
            Ok(StudyCandidate {
                label: text(m, "label")?,
                observations: small(m, "observations")?,
                cost: real(m, "cost")?,
            })
        })
        .collect()
}

fn consumed_handle(
    consumed: antecedent::analysis::choice_inference::ConsumedChoiceResult,
) -> ConsumedChoiceResultHandle {
    let result = consumed.result();
    let summary = json!({
        "identity": consumed.identity(), "procedure": consumed.procedure().identifier(),
        "paradigm": result.paradigm.as_str(), "method": result.method, "values": result.values,
        "unsupported_claim": result.unsupported_claim, "contract_identity": consumed.contract().identity().to_hex(),
        "measurement": crate::measurement_api::measurement_value(&consumed.measurement()),
    });
    ConsumedChoiceResultHandle { summary: summary.to_string() }
}

/// A prepared choice-study analysis.
#[pyclass(name = "ChoiceInferenceHandle", skip_from_py_object)]
pub(crate) struct ChoiceInferenceHandle {
    inner: ChoiceInferenceSession,
}

/// A consumed choice inference result.
#[pyclass(name = "ConsumedChoiceResultHandle", skip_from_py_object)]
pub(crate) struct ConsumedChoiceResultHandle {
    summary: String,
}

#[pymethods]
impl ConsumedChoiceResultHandle {
    /// Identity, procedure, route, method and values, as JSON.
    fn summary_json(&self) -> String {
        self.summary.clone()
    }
}

#[pymethods]
impl ChoiceInferenceHandle {
    /// Identity (hex) of the validated contract.
    fn contract_identity(&self) -> String {
        self.inner.contract_identity()
    }

    /// Procedure cell and its matrix status, as JSON.
    fn summary_json(&self) -> String {
        json!({
            "identity": self.inner.contract_identity(),
            "procedure": self.inner.contract().cell().identifier(),
            "status": status_json(&self.inner.cell_status()),
        })
        .to_string()
    }

    /// Run the route a request names.
    #[pyo3(signature = (request_json, cancel=None))]
    fn analyse(
        &self,
        py: Python<'_>,
        request_json: &str,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let request = request_of(&parse(request_json, "choice request")?)?;
        let ctx = execution_context(0, None, cancel);
        let result = crate::detach_catch(py, || Ok(self.inner.analyse(&request, &ctx)))?;
        Ok(match result {
            Ok(outcome) => (
                Some(
                    json!({
                        "paradigm": outcome.result.paradigm.as_str(),
                        "procedure": outcome.procedure.identifier(),
                        "method": outcome.result.method,
                        "values": outcome.result.values,
                        "unsupported_claim": outcome.result.unsupported_claim,
                        "contract_identity": outcome.contract_identity,
                        "look": outcome.request.look(),
                        "measurement": crate::measurement_api::measurement_value(
                            &outcome.measurement()
                        ),
                    })
                    .to_string(),
                ),
                None,
            ),
            Err(refusal) => refused(&refusal),
        })
    }

    /// Exact operating characteristics of the contract's sequential procedure under a kernel.
    #[pyo3(signature = (kernel_json, cancel=None))]
    fn operating_characteristics(
        &self,
        py: Python<'_>,
        kernel_json: &str,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let kernel = kernel_of(&parse(kernel_json, "choice kernel")?)?;
        let ctx = execution_context(0, None, cancel);
        let result =
            crate::detach_catch(py, || Ok(self.inner.operating_characteristics(&kernel, &ctx)))?;
        Ok(match result {
            Ok(oc) => (
                Some(
                    json!({
                        "selection": oc.selection,
                        "undecided": oc.undecided,
                        "expected_enrolled": oc.expected_enrolled,
                        "rule_stop": oc.rule_stop,
                        "horizon_probability": oc.horizon_probability,
                        "work_units": oc.work_units,
                        "statement": oc.statement,
                        "measurement": crate::measurement_api::measurement_value(
                            &ChoiceInferenceSession::operating_characteristics_measurement()
                        ),
                    })
                    .to_string(),
                ),
                None,
            ),
            Err(refusal) => refused(&refusal),
        })
    }

    /// Rank candidate studies by EVSI about the pooled posterior at a look.
    #[pyo3(signature = (ranking_json, cancel=None))]
    fn rank_studies(
        &self,
        py: Python<'_>,
        ranking_json: &str,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let value = parse(ranking_json, "choice ranking")?;
        let map = object(&value, "ranking")?;
        let look = small(map, "look")? as usize;
        let values = reals(map, "values")?;
        let candidates = candidates_of(&value)?;
        let seed = member(map, "seed")?
            .as_u64()
            .ok_or_else(|| crate::value_err("`seed` must be a non-negative integer"))?;
        let ctx = execution_context(seed, None, cancel);
        let result = crate::detach_catch(py, || {
            Ok(self.inner.rank_studies(look, &values, &candidates, seed, &ctx))
        })?;
        Ok(match result {
            Ok(rows) => (
                Some(ranking_rows_json(
                    &rows,
                    &crate::measurement_api::measurement_value(
                        &ChoiceInferenceSession::study_ranking_measurement(),
                    ),
                )),
                None,
            ),
            Err(refusal) => refused(&refusal),
        })
    }

    /// Rank bounded repeated-choice studies under the native hierarchical posterior.
    #[pyo3(signature = (ranking_json, cancel=None))]
    fn rank_hierarchical_studies(
        &self,
        py: Python<'_>,
        ranking_json: &str,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let value = parse(ranking_json, "hierarchical choice ranking")?;
        let map = object(&value, "hierarchical choice ranking")?;
        let request = request_of(member(map, "request")?)?;
        let values = reals(map, "values")?;
        let candidates = candidates_of(&value)?;
        let ctx = execution_context(0, None, cancel);
        let result = crate::detach_catch(py, || {
            Ok(self.inner.rank_hierarchical_studies(&request, &values, &candidates, &ctx))
        })?;
        Ok(match result {
            Ok(rows) => (
                Some(ranking_rows_json(
                    &rows,
                    &crate::measurement_api::measurement_value(
                        &ChoiceInferenceSession::hierarchical_study_ranking_measurement(),
                    ),
                )),
                None,
            ),
            Err(refusal) => refused(&refusal),
        })
    }

    /// Withdraw one retained source from the current evidence ledger.
    fn withdraw_source(&mut self, label: &str, reason: &str) -> Refused<bool> {
        match self.inner.withdraw_source(label, reason) {
            Ok(()) => (Some(true), None),
            Err(e) => refused(&e),
        }
    }

    /// Replay an artifact against this session's current source authority.
    #[pyo3(signature = (artifact, expected_identity, cancel=None))]
    fn consume_current(
        &self,
        py: Python<'_>,
        artifact: &[u8],
        expected_identity: &str,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<ConsumedChoiceResultHandle>> {
        let ctx = execution_context(0, None, cancel);
        let lease = match antecedent::execution::retain(&ctx, artifact.len() as u64) {
            Ok(lease) => lease,
            Err(e) => {
                return Ok(refused(&ChoiceInferenceRefusal {
                    code: if ctx.cancellation.is_cancelled() {
                        "execution_cancelled"
                    } else {
                        "execution_resource_limit"
                    },
                    detail: "choice_inference.artifact_admission".into(),
                    message: e.to_string(),
                }));
            }
        };
        let bytes = match open_result(artifact) {
            Ok(family) => family,
            Err(refusal) => return Ok(refused(&refusal)),
        };
        let result = crate::detach_catch(py, || {
            Ok(self.inner.consume_current(&bytes, expected_identity, &ctx))
        })?;
        drop(lease);
        Ok(match result {
            Ok(result) => (Some(consumed_handle(result)), None),
            Err(e) => refused(&e),
        })
    }

    /// An interval for the whole procedure: refused.
    fn interval(&self) -> Option<String> {
        self.inner.interval().err().map(|r| refusal_value(&r).to_string())
    }

    /// The interval of one result of a measured choice cell.
    #[pyo3(signature = (request_json, cancel=None))]
    #[allow(deprecated, reason = "the deprecated direct interval stays reachable until 4.0")]
    fn measured_interval(
        &self,
        py: Python<'_>,
        request_json: &str,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<(Option<crate::measured_inference_api::NativeMeasuredInference>, Option<String>)>
    {
        let request = request_of(&parse(request_json, "choice request")?)?;
        let ctx = execution_context(0, None, cancel);
        let result = crate::detach_catch(py, || {
            Ok(self.inner.measured_interval(&request, "measured-choice-interval", &ctx))
        })?;
        Ok(match result {
            Ok(measured) => (
                Some(crate::measured_inference_api::NativeMeasuredInference::from_io(measured)?),
                None,
            ),
            Err(refusal) => (None, Some(refusal_value(&refusal).to_string())),
        })
    }

    /// Export a result bound to its contract as a study container whose node retains the
    /// artifact identity.
    #[pyo3(signature = (request_json, artifact_id, cancel=None))]
    fn export_result(
        &self,
        py: Python<'_>,
        request_json: &str,
        artifact_id: &str,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<Py<PyBytes>>> {
        let request = request_of(&parse(request_json, "choice request")?)?;
        let ctx = execution_context(0, None, cancel);
        let result =
            crate::detach_catch(py, || Ok(self.inner.export_result(&request, artifact_id, &ctx)))?;
        Ok(match result {
            Ok(bytes) => {
                let identity = ChoiceInferenceResultArtifact::decode_unchecked(&bytes)
                    .map_err(|error| crate::serialization_err(error.to_string()))?
                    .identity;
                let container = crate::bridge::family_output(
                    FAMILY_KIND,
                    &serde_json::json!(identity),
                    &bytes,
                )?;
                (Some(PyBytes::new(py, &container).unbind()), None)
            }
            Err(refusal) => refused(&refusal),
        })
    }
}

/// Validate a retained choice study and prepare the analysis.
#[pyfunction]
#[pyo3(signature = (declaration_json, cancel=None))]
fn choice_inference_prepare(
    py: Python<'_>,
    declaration_json: &str,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Refused<ChoiceInferenceHandle>> {
    let ctx = execution_context(0, None, cancel);
    let quote = (declaration_json.len() as u64)
        .checked_mul(4)
        .ok_or_else(|| crate::value_err("choice declaration admission overflow"))?;
    let lease = match antecedent::execution::retain(&ctx, quote) {
        Ok(lease) => lease,
        Err(e) => {
            return Ok(refused(&ChoiceInferenceRefusal {
                code: if ctx.cancellation.is_cancelled() {
                    "execution_cancelled"
                } else {
                    "execution_resource_limit"
                },
                detail: "choice_inference.declaration_admission".into(),
                message: e.to_string(),
            }));
        }
    };
    let value = parse(declaration_json, "choice study")?;
    let wire: ChoiceDeclarationWire = serde_json::from_value(value)
        .map_err(|error| crate::value_err(format!("invalid choice study declaration: {error}")))?;
    let mut declaration =
        declaration_from_wire(&wire).map_err(|e| crate::value_err(e.to_string()))?;
    drop(wire);
    // A retained posterior is the study container its export wrote; the replay reads its one
    // family node.
    for source in &mut declaration.retained_sources {
        if let Some(proof) = &mut source.posterior_proof {
            match open_result(&proof.artifact) {
                Ok(family) => proof.artifact = family,
                Err(refusal) => return Ok(refused(&refusal)),
            }
        }
    }
    let result = crate::detach_catch(py, || {
        Ok(ChoiceInferenceSession::prepare_with_context(declaration, &ctx))
    })?;
    drop(lease);
    Ok(match result {
        Ok(inner) => (Some(ChoiceInferenceHandle { inner }), None),
        Err(refusals) => {
            let mut first = refusals.first().map_or_else(|| json!({}), refusal_value);
            first["refusals"] = Json::Array(refusals.iter().map(refusal_value).collect());
            (None, Some(first.to_string()))
        }
    })
}

/// Reconstruct a retained source from an independently identified native posterior.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity, label, discount, cancel=None))]
fn choice_inference_retained_source(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity: &str,
    label: &str,
    discount: f64,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Refused<String>> {
    let ctx = execution_context(0, None, cancel);
    let lease = match antecedent::execution::retain(&ctx, artifact.len() as u64) {
        Ok(lease) => lease,
        Err(e) => {
            return Ok(refused(&ChoiceInferenceRefusal {
                code: if ctx.cancellation.is_cancelled() {
                    "execution_cancelled"
                } else {
                    "execution_resource_limit"
                },
                detail: "choice_inference.source_admission".into(),
                message: e.to_string(),
            }));
        }
    };
    let bytes = artifact.to_vec();
    let result = crate::detach_catch(py, || {
        Ok(open_result(&bytes).and_then(|family| {
            retained_source_from_artifact(&family, expected_identity, label, discount, &ctx)
        }))
    })?;
    drop(lease);
    Ok(match result {
        Ok(source) => (Some(json!({"label":source.label,"options":source.option_labels,"meaning":source.meaning,"population":source.population,"counts":source.counts,"observation_ids":source.observation_ids,"discount":source.discount}).to_string()), None),
        Err(e) => refused(&e),
    })
}

/// Consume a choice inference result artifact by replay and recomputation.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity=None, cancel=None))]
fn choice_inference_result_consume(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity: Option<&str>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Refused<ConsumedChoiceResultHandle>> {
    let ctx = execution_context(0, None, cancel);
    let lease = match antecedent::execution::retain(&ctx, artifact.len() as u64) {
        Ok(lease) => lease,
        Err(e) => {
            return Ok(refused(&ChoiceInferenceRefusal {
                code: if ctx.cancellation.is_cancelled() {
                    "execution_cancelled"
                } else {
                    "execution_resource_limit"
                },
                detail: "choice_inference.artifact_admission".into(),
                message: e.to_string(),
            }));
        }
    };
    let bytes = match open_result(artifact) {
        Ok(family) => family,
        Err(refusal) => return Ok(refused(&refusal)),
    };
    let result = crate::detach_catch(py, || {
        Ok(consume_choice_inference_result_artifact(&bytes, expected_identity, &ctx))
    })?;
    drop(lease);
    Ok(match result {
        Ok(consumed) => (Some(consumed_handle(consumed)), None),
        Err(refusal) => refused(&refusal),
    })
}

/// A supplied posterior has no live session, look, or retained-source authority.
/// A session ranking must continue through its own conflict and withdrawal gates.
#[pyclass(frozen, module = "antecedent._native")]
struct PreparedChoiceRanking {
    program: CompiledChoiceStudyRanking,
}

#[pyfunction]
fn prepare_choice_ranking(ranking_json: &str) -> PyResult<PreparedChoiceRanking> {
    let value = parse(ranking_json, "supplied choice ranking")?;
    let map = object(&value, "ranking")?;
    let posterior = match text(map, "kind")?.as_str() {
        "pooled" => ChoicePosterior::Pooled {
            alpha: reals(map, "alpha")?,
            seed: crate::measurement_model_api::unsigned(map, "seed")?,
        },
        "hierarchical" => ChoicePosterior::Hierarchical {
            prior: HierarchicalChoicePrior {
                shapes: reals(map, "shapes")?,
                log_concentration_mean: real(map, "log_concentration_mean")?,
                log_concentration_sd: real(map, "log_concentration_sd")?,
            },
            respondents: serde_json::from_value(member(map, "respondents")?.clone())
                .map_err(|error| crate::value_err(format!("invalid respondent counts: {error}")))?,
        },
        _ => return Err(crate::value_err("unknown choice posterior")),
    };
    let ctx = crate::execution_api::context(0);
    let program = compile_choice_study_ranking(
        posterior,
        reals(map, "values")?,
        candidates_of(&value)?,
        &ctx,
    )
    .map_err(crate::py_err)?;
    Ok(PreparedChoiceRanking { program })
}

#[pymethods]
impl PreparedChoiceRanking {
    #[pyo3(signature = (*, cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let ctx = execution_context(0, None, cancel);
        let rows = match crate::detach_catch(py, || Ok(self.program.execute(&ctx)))? {
            Ok(rows) => rows,
            Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
            Err(TerminalError::Kernel(error)) => {
                return Ok(refused(&ChoiceInferenceRefusal {
                    code: error.registered_code(),
                    detail: "choice_inference.ranking_invalid".into(),
                    message: error.to_string(),
                }));
            }
        };
        let measurement = crate::measurement_api::measurement_value(&self.program.measurement());
        Ok((Some(ranking_rows_json(&rows, &measurement)), None))
    }
}

fn ranking_rows_json(
    rows: &[antecedent::analysis::choice_inference::StudyRank],
    measurement: &Json,
) -> String {
    use antecedent::analysis::choice_inference::EvsiMethod;
    Json::Array(rows.iter().map(|r| {
        let method = match r.method {
            EvsiMethod::Exact { compositions } => json!({"kind":"exact","compositions":compositions}),
            EvsiMethod::HierarchicalQuadrature { compositions, max_reported_change, predictive_mass_error } =>
                json!({"kind":"hierarchical_quadrature","compositions":compositions,"max_reported_change":max_reported_change,"predictive_mass_error":predictive_mass_error}),
            EvsiMethod::MonteCarlo { draws } => json!({"kind":"monte_carlo","draws":draws}),
        };
        json!({
            "measurement":measurement,"label":r.candidate.label,
            "observations":r.candidate.observations,"cost":r.candidate.cost,
            "evsi":r.evsi,"standard_error":r.standard_error,"net_value":r.net_value,
            "rank_uncertain":r.rank_uncertain,"method":method,
        })
    }).collect()).to_string()
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedChoiceRanking>()?;
    module.add_function(wrap_pyfunction!(prepare_choice_ranking, module)?)?;
    module.add_class::<ChoiceInferenceHandle>()?;
    module.add_class::<ConsumedChoiceResultHandle>()?;
    module.add_function(wrap_pyfunction!(choice_inference_prepare, module)?)?;
    module.add_function(wrap_pyfunction!(choice_inference_retained_source, module)?)?;
    module.add_function(wrap_pyfunction!(choice_inference_result_consume, module)?)?;
    Ok(())
}
