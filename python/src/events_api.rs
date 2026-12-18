//! Python bridge for compiler-owned event forecasts and world decisions.

use antecedent::Study;
use antecedent::analysis::events::{
    AcceptedExcitation, BaselineFeature, BridgeContract, Continuation, DeclaredQuantity,
    EventBelief, EventError, EventForecastRequest, EventHistory, EventLaw, EventObservation,
    EventStudyRequest, EventWindow, EventWorldRequest, ExcitationChallenge, ExcitationReading,
    ExcitationSubject, ExcludedShock, ForecastAssessmentRequest, HawkesParameters, MarkPrototype,
    MarkedArrival, MarkedExcitationChallenge, MarkedFitSpec, MarkedHistory, MarkedParameters,
    MarkedReleaseComparisonRequest, PreparedEventForecast, PreparedEventLikelihood,
    PreparedEventStudy, PreparedEventUpdate, PreparedEventWorlds, PreparedExcitationChallenge,
    PreparedExcitationOffspring, PreparedExcitationQuestion, PreparedForecastAssessment,
    PreparedMarkedChallenge, PreparedMarkedDraw, PreparedMarkedFit, PreparedMarkedLikelihood,
    PreparedMarkedOffspring, PreparedMemberReleaseStudy, PreparedReleaseComparison,
    PreparedReleaseLaw, PreparedReleaseQuestion, PreparedShock, QuestionChallenge, ReleaseAction,
    ReleaseComparisonRequest, ReleaseDraw, ReleaseQuestion, parameter_bridge,
};
use antecedent::analysis::structure_members::{DeclaredStructure, StructureMembers};
use antecedent::design::decision_artifact::{contract_from_json_within, result_to_json};
use antecedent::design::evsi::{CostToUtilityMap, StudyCostSpec};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyModule};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

use crate::provider_api::PyProviderVerificationReceipt;
use crate::transport_common::execution_context;
use crate::{PyCancellationToken, detach_catch};

fn error(value: EventError) -> PyErr {
    match value {
        EventError::Compiler(error) => crate::errors::py_err(error),
        other => crate::errors::value_err(other.to_string()),
    }
}

fn parse<T: serde::de::DeserializeOwned>(text: &str) -> PyResult<T> {
    crate::bridge::check_declared_len(text.len(), "event request")?;
    crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?)
        .map_err(|e| crate::errors::value_err(e.to_string()))
}

fn encode(value: &impl serde::Serialize) -> PyResult<String> {
    serde_json::to_string(value).map_err(|e| crate::errors::value_err(e.to_string()))
}

#[pyclass(name = "NativePreparedEventProgram")]
struct NativePreparedEventProgram {
    inner: Prepared,
}

#[allow(
    clippy::large_enum_variant,
    reason = "each Python handle holds one prepared program; the variants are never collected"
)]
enum Prepared {
    Forecast(PreparedEventForecast),
    Likelihood(PreparedEventLikelihood),
    Worlds(PreparedEventWorlds),
    Assessment(PreparedForecastAssessment),
    Update(PreparedEventUpdate),
    Study(PreparedEventStudy),
    Challenge(PreparedExcitationChallenge, bool),
    MarkedLikelihood(PreparedMarkedLikelihood),
    MarkedFit(PreparedMarkedFit),
    MarkedChallenge(PreparedMarkedChallenge, bool),
    Offspring(PreparedExcitationOffspring),
    MarkedOffspring(PreparedMarkedOffspring),
    Release(PreparedReleaseComparison),
    Question(Box<PreparedReleaseQuestion>),
    Bridge(Box<PreparedExcitationQuestion>),
    Draw(PreparedMarkedDraw),
    Law(PreparedReleaseLaw),
    Shock(PreparedShock),
    MemberStudy(PreparedMemberReleaseStudy),
}

fn plan_view_of(prepared: &Prepared) -> antecedent::planner::PlanView {
    match prepared {
        Prepared::Forecast(p) => p.plan_view(),
        Prepared::Likelihood(p) => p.plan_view(),
        Prepared::Worlds(p) => p.plan_view(),
        Prepared::Assessment(p) => p.plan_view(),
        Prepared::Update(p) => p.plan_view(),
        Prepared::Study(p) => p.plan_view(),
        Prepared::Challenge(p, _) => p.plan_view(),
        Prepared::MarkedLikelihood(p) => p.plan_view(),
        Prepared::MarkedFit(p) => p.plan_view(),
        Prepared::MarkedChallenge(p, _) => p.plan_view(),
        Prepared::Offspring(p) => p.plan_view(),
        Prepared::MarkedOffspring(p) => p.plan_view(),
        Prepared::Release(p) => p.plan_view(),
        Prepared::Question(p) => p.plan_view(),
        Prepared::Bridge(p) => p.plan_view(),
        Prepared::Draw(p) => p.plan_view(),
        Prepared::Law(p) => p.plan_view(),
        Prepared::Shock(p) => p.plan_view(),
        Prepared::MemberStudy(p) => p.plan_view(),
    }
}

#[pymethods]
impl NativePreparedEventProgram {
    fn replay_identity(&self) -> PyResult<String> {
        match &self.inner {
            Prepared::Forecast(p) => Ok(p.program_identity().to_hex()),
            Prepared::Worlds(p) => Ok(p.program_identity().to_hex()),
            _ => Err(crate::errors::value_err("replay accepts forecast and world declarations")),
        }
    }

    fn unit_support(&self) -> Option<String> {
        crate::errors::unit_support_json(&plan_view_of(&self.inner))
    }

    fn inspect(&self) -> String {
        let view = plan_view_of(&self.inner).to_json();
        match &self.inner {
            // The question's structural evidence is the provenance digest or the identity of the
            // declared structure it cites, with the structure's members, beside the compiled plan.
            Prepared::Bridge(plan) => json!({
                "operation": "excitation_bridge", "evidence": plan.evidence(),
                "structure": members_json(plan.members()), "plan": view,
            })
            .to_string(),
            Prepared::Question(plan) => json!({
                "operation": "excitation_question",
                "evidence": plan.evidence(),
                "structure": members_json(plan.members()),
                "plan": view,
            })
            .to_string(),
            _ => view.to_string(),
        }
    }

    #[pyo3(signature = (memory_bytes=None, cancel=None))]
    fn execute(
        &self,
        py: Python<'_>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<PyCancellationToken>,
    ) -> PyResult<NativeEventResult> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let ctx = execution_context(0, memory_bytes, cancel);
        let mut fitted = None;
        let mut marked_paths = None;
        let (law, report, artifact, accepted) = detach_catch(py, || -> PyResult<_> {
            match &self.inner {
                Prepared::Forecast(p) => {
                    Ok((Some(p.execute(&ctx).map_err(error)?), Value::Null, None, None))
                }
                Prepared::Likelihood(p) => {
                    let likelihood = p.execute(&ctx).map_err(error)?;
                    Ok((
                        None,
                        json!({"log_likelihood": likelihood, "zero_density": likelihood == f64::NEG_INFINITY}),
                        None,
                        None,
                    ))
                }
                Prepared::Worlds(p) => {
                    let w = p.execute(&ctx).map_err(error)?;
                    let decision = w
                        .decision
                        .as_ref()
                        .map(|decision| {
                            let encoded = result_to_json(decision, &w.distribution)
                                .map_err(|e| crate::errors::value_err(e.to_string()))?;
                            parse::<Value>(&encoded)
                        })
                        .transpose()?;
                    let identity = w.distribution.metadata().identity.causal_contract_id.clone();
                    let artifact = w
                        .distribution
                        .to_bytes(&identity)
                        .map_err(|e| crate::errors::value_err(e.to_string()))?;
                    Ok((
                        None,
                        json!({
                            "program": identity, "grid": w.grid, "decision": decision,
                            "outcome_monte_carlo_standard_errors": w.outcome_monte_carlo_standard_errors,
                            "event_meaning": w.event_meaning, "release_supported": w.release_supported,
                            "provider_receipt": w.provider_receipt, "distribution_identity": w.distribution.metadata().identity,
                        }),
                        Some(artifact),
                        None,
                    ))
                }
                Prepared::Assessment(p) => {
                    Ok((None, json!(p.execute(&ctx).map_err(error)?), None, None))
                }
                Prepared::Study(p) => {
                    let mut value = json!(p.execute(&ctx).map_err(error)?);
                    // Only a release study reports that its signal prices the release.
                    if p.release_information()
                        && let Some(object) = value.as_object_mut()
                    {
                        object.insert("release_information".into(), Value::Bool(true));
                    }
                    Ok((None, value, None, None))
                }
                Prepared::Challenge(p, true) => {
                    let pair = p.execute_with_subject(&ctx).map_err(error)?;
                    let report = json!(pair.0);
                    fitted = Some(Arc::new(pair));
                    Ok((None, report, None, None))
                }
                Prepared::Challenge(p, false) => {
                    Ok((None, json!(p.execute(&ctx).map_err(error)?), None, None))
                }
                Prepared::MarkedLikelihood(p) => {
                    let likelihood = p.execute(&ctx).map_err(error)?;
                    Ok((None, json!({"log_likelihood": likelihood}), None, None))
                }
                Prepared::MarkedFit(p) => {
                    Ok((None, json!(p.execute(&ctx).map_err(error)?), None, None))
                }
                Prepared::MarkedChallenge(p, true) => {
                    let pair = p.execute_with_subject(&ctx).map_err(error)?;
                    let report = json!(pair.0);
                    fitted = Some(Arc::new(pair));
                    Ok((None, report, None, None))
                }
                Prepared::MarkedChallenge(p, false) => {
                    Ok((None, json!(p.execute(&ctx).map_err(error)?), None, None))
                }
                Prepared::Offspring(p) => {
                    Ok((None, json!(p.execute(&ctx).map_err(error)?), None, None))
                }
                Prepared::MarkedOffspring(p) => {
                    Ok((None, json!(p.execute(&ctx).map_err(error)?), None, None))
                }
                Prepared::Release(p) => {
                    Ok((None, json!(p.execute(&ctx).map_err(error)?), None, None))
                }
                Prepared::Update(p) => {
                    let (law, belief) = p.execute_with_belief(&ctx).map_err(error)?;
                    Ok((Some(law), json!({"updated_belief": belief}), None, None))
                }
                Prepared::Shock(plan) => {
                    Ok((None, json!(plan.execute(&ctx).map_err(error)?), None, None))
                }
                Prepared::MemberStudy(plan) => {
                    Ok((None, json!(plan.execute(&ctx).map_err(error)?), None, None))
                }
                Prepared::Question(plan) => execute_question(plan, &ctx),
                Prepared::Bridge(plan) => {
                    let accepted = plan.execute(&ctx).map_err(error)?;
                    let report = accepted_report(&accepted);
                    Ok((None, report, None, Some(Arc::new(accepted))))
                }
                Prepared::Draw(plan) => {
                    let paths = plan.execute(&ctx).map_err(error)?;
                    let report = json!({"operation":"marked_draw", "path_count":paths.len()});
                    marked_paths = Some(paths);
                    Ok((None, report, None, None))
                }
                Prepared::Law(plan) => {
                    Ok((Some(plan.execute(&ctx).map_err(error)?), Value::Null, None, None))
                }
            }
        })?;
        Ok(NativeEventResult { fitted, marked_paths, law, report, artifact, accepted })
    }

    #[pyo3(signature = (kind, memory_bytes=None, cancel=None))]
    fn count_interval(
        &self,
        py: Python<'_>,
        kind: usize,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<PyCancellationToken>,
    ) -> PyResult<String> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let Prepared::Forecast(forecast) = &self.inner else {
            return Err(crate::errors::value_err("count interval requires a compiled forecast"));
        };
        let ctx = execution_context(0, memory_bytes, cancel);
        let interval = detach_catch(py, || forecast.count_interval(kind, &ctx).map_err(error))?;
        encode(&interval)
    }
}

#[pyclass(name = "NativeEventResult")]
struct NativeEventResult {
    fitted: Option<Arc<(ExcitationReading, ExcitationSubject)>>,
    marked_paths: Option<Vec<Vec<MarkedArrival>>>,
    law: Option<EventLaw>,
    report: Value,
    artifact: Option<Vec<u8>>,
    accepted: Option<Arc<AcceptedExcitation>>,
}

#[pymethods]
impl NativeEventResult {
    fn report(&self) -> PyResult<String> {
        if let Some(law) = &self.law {
            encode(&json!({
                "program": law.identity().to_hex(), "meaning": law.meaning(), "window": law.window(),
                "path_count": law.paths().len(), "fit": law.fit(), "refit_parameters": law.refit_parameters(),
                "weights": law.weights(), "provider_receipt": law.provider_receipt(),
                "release_supported": law.release_supported(), "operation": self.report,
            }))
        } else {
            encode(&self.report)
        }
    }

    fn paths(&self) -> PyResult<String> {
        if let Some(paths) = &self.marked_paths {
            return encode(paths);
        }
        let law = self
            .law
            .as_ref()
            .ok_or_else(|| crate::errors::value_err("result is not an event law"))?;
        encode(&law.paths())
    }

    fn distribution<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.artifact
            .as_ref()
            .map(|bytes| PyBytes::new(py, bytes))
            .ok_or_else(|| crate::errors::value_err("result does not retain a world distribution"))
    }
}

#[derive(Deserialize)]
#[allow(
    clippy::large_enum_variant,
    reason = "the request is decoded once and consumed immediately, never stored"
)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Forecast {
        request: EventForecastRequest,
    },
    Likelihood {
        history: EventHistory,
        parameters: HawkesParameters,
    },
    Worlds {
        worlds: EventWorldRequest,
        contract: Option<String>,
    },
    Assessment {
        request: ForecastAssessmentRequest,
    },
    Update {
        prior: EventBelief,
        observation: EventObservation,
        forecast: EventWindow,
        paths: usize,
        max_events: usize,
        seed: u64,
    },
    Study {
        prior: EventBelief,
        request: EventStudyRequest,
        worlds: EventWorldRequest,
        contract: String,
        cost: Option<Cost>,
    },
    Offspring {
        parameters: HawkesParameters,
        source: usize,
        horizon: f64,
    },
    Challenge {
        request: ExcitationChallenge,
        #[serde(default)]
        retain_kernel: bool,
    },
    Release {
        parameters: HawkesParameters,
        challenge: ExcitationChallenge,
        earlier: f64,
        later: f64,
        window_end: f64,
    },
    MarkedLikelihood {
        history: MarkedHistory,
        parameters: MarkedParameters,
    },
    MarkedDraw {
        history: MarkedHistory,
        parameters: MarkedParameters,
        window: EventWindow,
        paths: usize,
        max_events: usize,
        seed: u64,
    },
    ExcitationBridge {
        bridge: BridgeWire,
    },
    ReleaseLaw {
        history: EventHistory,
        action: Option<ActionWire>,
        draw: DrawWire,
    },
    MarkedReleaseLaw {
        history: MarkedHistory,
        action: Option<ActionWire>,
        draw: DrawWire,
    },
    MarkedFit {
        history: MarkedHistory,
        fit: MarkedFitSpec,
    },
    MarkedOffspring {
        parameters: MarkedParameters,
        prototypes: Vec<MarkPrototype>,
        prototype: usize,
        horizon: f64,
    },
    MarkedChallenge {
        request: MarkedExcitationChallenge,
        #[serde(default)]
        retain_kernel: bool,
    },
    MarkedRelease {
        parameters: MarkedParameters,
        prototypes: Vec<MarkPrototype>,
        challenge: MarkedExcitationChallenge,
        earlier: f64,
        later: f64,
        window_end: f64,
    },
    ExcitationQuestion {
        challenge: ExcitationChallenge,
        bridge: BridgeWire,
        action: ActionWire,
        draw: DrawWire,
    },
    MarkedExcitationQuestion {
        challenge: MarkedExcitationChallenge,
        bridge: BridgeWire,
        action: ActionWire,
        draw: DrawWire,
    },
    Shock {
        history: EventHistory,
        feature: BaselineFeature,
        source: usize,
        target: usize,
        horizon: f64,
        instrument: String,
    },
    ReleaseStudy {
        prior: EventBelief,
        request: EventStudyRequest,
        worlds: EventWorldRequest,
        contract: String,
        cost: Option<Cost>,
    },
    MemberReleaseStudy {
        history: EventHistory,
        request: EventStudyRequest,
        worlds: EventWorldRequest,
        contract: String,
        cost: Option<Cost>,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cost {
    amount: f64,
    unit: String,
    utility_unit: String,
    #[serde(rename = "utility_per_cost")]
    utility_rate: f64,
}

#[pyfunction]
#[pyo3(signature = (request, source=None, receipt=None, graph=None, provenance=None, weights=None, memory_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments, reason = "the keyword arguments of events.prepare")]
fn events_prepare(
    py: Python<'_>,
    request: &str,
    source: Option<PyRef<'_, NativeEventResult>>,
    receipt: Option<PyRef<'_, PyProviderVerificationReceipt>>,
    graph: Option<&Bound<'_, PyAny>>,
    provenance: Option<HashMap<String, String>>,
    weights: Option<Vec<f64>>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<PyCancellationToken>,
) -> PyResult<NativePreparedEventProgram> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let law = source.as_ref().and_then(|item| item.law.clone());
    let accepted = source.as_ref().and_then(|item| item.accepted.clone());
    let fitted = source.as_ref().and_then(|item| item.fitted.clone());
    if source.is_some() && law.is_none() && accepted.is_none() && fitted.is_none() {
        return Err(crate::errors::value_err("source result does not retain an event law"));
    }
    let receipt = receipt.as_ref().map(|r| r.inner.clone());
    let discovery = match graph {
        Some(graph) => Some(declared_structure(graph, provenance, weights)?),
        None if provenance.is_none() && weights.is_none() => None,
        None => return Err(crate::errors::value_err(NEEDS_STRUCTURE)),
    };
    let ctx = execution_context(0, memory_bytes, cancel);
    let inner = detach_catch(py, || -> PyResult<_> {
        let request: Request = parse(request)?;
        let drawing =
            matches!(&request, Request::ReleaseLaw { .. } | Request::MarkedReleaseLaw { .. });
        if fitted.is_some() && !matches!(&request, Request::ExcitationBridge { .. }) {
            return Err(crate::errors::value_err(
                "a fitted challenge is only a source for an excitation bridge",
            ));
        }
        if accepted.is_some()
            && law.is_none()
            && !drawing
            && !matches!(
                &request,
                Request::ReleaseStudy { .. } | Request::MemberReleaseStudy { .. }
            )
        {
            return Err(crate::errors::value_err("accepted excitation requires a release request"));
        }
        if law.is_some()
            && !drawing
            && !matches!(&request, Request::Worlds { .. } | Request::ReleaseStudy { .. })
        {
            return Err(crate::errors::value_err(
                "retained event law is only used by world composition",
            ));
        }
        if matches!(&request, Request::ReleaseStudy { .. } | Request::MemberReleaseStudy { .. })
            && accepted.is_none()
        {
            return Err(crate::errors::value_err(
                "a release study needs the excitation the bridge accepted",
            ));
        }
        if receipt.is_some() && !matches!(&request, Request::Forecast { .. }) {
            return Err(crate::errors::value_err(
                "provider receipts are only used by external forecasts",
            ));
        }
        let contract = |json: &str| {
            contract_from_json_within(
                json,
                &crate::transport_common::execution_context(0, None, None),
            )
            .map_err(|e| crate::errors::value_err(e.to_string()))
        };
        Ok(match request {
            Request::Forecast { request } => Prepared::Forecast(
                Study::prepare_event_forecast(request, receipt.as_ref(), &ctx).map_err(error)?,
            ),
            Request::Likelihood { history, parameters } => Prepared::Likelihood(
                Study::prepare_event_likelihood(history, parameters, &ctx).map_err(error)?,
            ),
            Request::Worlds { worlds, contract: declaration } => {
                let law = law.as_ref().ok_or_else(|| {
                    crate::errors::value_err("worlds require a retained compiled forecast")
                })?;
                let declaration = declaration.as_deref().map(contract).transpose()?;
                Prepared::Worlds(
                    Study::prepare_event_worlds(law, worlds, declaration, &ctx).map_err(error)?,
                )
            }
            Request::Assessment { request } => {
                Prepared::Assessment(Study::prepare_event_assessment(request, &ctx).map_err(error)?)
            }
            Request::Update { prior, observation, forecast, paths, max_events, seed } => {
                Prepared::Update(
                    Study::prepare_event_update(
                        prior,
                        observation,
                        forecast,
                        paths,
                        max_events,
                        seed,
                        &ctx,
                    )
                    .map_err(error)?,
                )
            }
            Request::Study { prior, request, worlds, contract: declaration, cost } => {
                let cost = cost.map(|c| {
                    (
                        StudyCostSpec { amount: c.amount, unit: c.unit.clone() },
                        CostToUtilityMap {
                            cost_unit: c.unit,
                            utility_unit: c.utility_unit,
                            utility_per_cost: c.utility_rate,
                        },
                    )
                });
                Prepared::Study(
                    Study::prepare_event_study(
                        prior,
                        request,
                        worlds,
                        contract(&declaration)?,
                        cost,
                        &ctx,
                    )
                    .map_err(error)?,
                )
            }
            Request::Offspring { parameters, source, horizon } => Prepared::Offspring(
                Study::prepare_excitation_offspring(parameters, source, horizon, &ctx)
                    .map_err(error)?,
            ),
            Request::Challenge { request, retain_kernel } => Prepared::Challenge(
                Study::prepare_excitation_challenge(request, &ctx).map_err(error)?,
                retain_kernel,
            ),
            Request::Release { parameters, challenge, earlier, later, window_end } => {
                Prepared::Release(
                    Study::prepare_release_comparison(
                        ReleaseComparisonRequest {
                            parameters,
                            challenge,
                            earlier,
                            later,
                            window_end,
                        },
                        &ctx,
                    )
                    .map_err(error)?,
                )
            }
            Request::MarkedLikelihood { history, parameters } => Prepared::MarkedLikelihood(
                Study::prepare_marked_likelihood(history, parameters, &ctx).map_err(error)?,
            ),
            Request::MarkedDraw { history, parameters, window, paths, max_events, seed } => {
                Prepared::Draw(
                    Study::prepare_marked_draw(
                        history, parameters, window, paths, max_events, seed, &ctx,
                    )
                    .map_err(error)?,
                )
            }
            Request::ExcitationBridge { bridge } => {
                let (reading, subject) = fitted.as_deref().ok_or_else(|| {
                    crate::errors::value_err(
                        "excitation bridge requires a challenge run with retain_kernel",
                    )
                })?;
                let structure =
                    discovery.clone().ok_or_else(|| crate::errors::value_err(NEEDS_STRUCTURE))?;
                Prepared::Bridge(Box::new(
                    Study::prepare_excitation_question(
                        reading.clone(),
                        subject.clone(),
                        bridge_contract(bridge)?,
                        structure,
                        &ctx,
                    )
                    .map_err(error)?,
                ))
            }
            Request::ReleaseLaw { history, action, draw } => prepare_law(
                accepted.as_deref(),
                Continuation::Catalog(&history),
                action,
                draw,
                &ctx,
            )?,
            Request::MarkedReleaseLaw { history, action, draw } => prepare_law(
                accepted.as_deref(),
                Continuation::Marked(&history),
                action,
                draw,
                &ctx,
            )?,
            Request::MarkedFit { history, fit } => {
                Prepared::MarkedFit(Study::prepare_marked_fit(history, fit, &ctx).map_err(error)?)
            }
            Request::MarkedOffspring { parameters, prototypes, prototype, horizon } => {
                Prepared::MarkedOffspring(
                    Study::prepare_marked_offspring(
                        parameters, prototypes, prototype, horizon, &ctx,
                    )
                    .map_err(error)?,
                )
            }
            Request::MarkedChallenge { request, retain_kernel } => Prepared::MarkedChallenge(
                Study::prepare_marked_challenge(request, &ctx).map_err(error)?,
                retain_kernel,
            ),
            Request::MarkedRelease {
                parameters,
                prototypes,
                challenge,
                earlier,
                later,
                window_end,
            } => Prepared::Release(
                Study::prepare_marked_release_comparison(
                    MarkedReleaseComparisonRequest {
                        parameters,
                        prototypes,
                        challenge,
                        earlier,
                        later,
                        window_end,
                    },
                    &ctx,
                )
                .map_err(error)?,
            ),
            Request::ExcitationQuestion { challenge, bridge, action, draw } => {
                let discovery =
                    discovery.clone().ok_or_else(|| crate::errors::value_err(NEEDS_STRUCTURE))?;
                let question = ReleaseQuestion {
                    challenge: QuestionChallenge::Catalog(challenge),
                    bridge: bridge_contract(bridge)?,
                    action: release_action(action),
                    draw: release_draw(draw),
                };
                Prepared::Question(Box::new(
                    Study::prepare_release_question(question, &discovery, &ctx).map_err(error)?,
                ))
            }
            Request::MarkedExcitationQuestion { challenge, bridge, action, draw } => {
                let discovery =
                    discovery.clone().ok_or_else(|| crate::errors::value_err(NEEDS_STRUCTURE))?;
                let question = ReleaseQuestion {
                    challenge: QuestionChallenge::Marked(challenge),
                    bridge: bridge_contract(bridge)?,
                    action: release_action(action),
                    draw: release_draw(draw),
                };
                Prepared::Question(Box::new(
                    Study::prepare_release_question(question, &discovery, &ctx).map_err(error)?,
                ))
            }
            Request::Shock { history, feature, source, target, horizon, instrument } => {
                Prepared::Shock(
                    Study::prepare_shock_query(
                        ExcludedShock { history, feature, source, target, horizon, instrument },
                        &ctx,
                    )
                    .map_err(error)?,
                )
            }
            Request::ReleaseStudy { prior, request, worlds, contract: declaration, cost } => {
                let accepted = accepted.clone().ok_or_else(|| {
                    crate::errors::value_err(
                        "a release study needs the excitation the bridge accepted",
                    )
                })?;
                let cost = cost.map(|c| {
                    (
                        StudyCostSpec { amount: c.amount, unit: c.unit.clone() },
                        CostToUtilityMap {
                            cost_unit: c.unit,
                            utility_unit: c.utility_unit,
                            utility_per_cost: c.utility_rate,
                        },
                    )
                });
                Prepared::Study(
                    Study::prepare_release_study(
                        &accepted,
                        prior,
                        request,
                        worlds,
                        contract(&declaration)?,
                        cost,
                        &ctx,
                    )
                    .map_err(error)?,
                )
            }
            Request::MemberReleaseStudy {
                history,
                request,
                worlds,
                contract: declaration,
                cost,
            } => {
                let accepted = accepted.clone().ok_or_else(|| {
                    crate::errors::value_err(
                        "a release study needs the excitation the bridge accepted",
                    )
                })?;
                let cost = cost.map(|c| {
                    (
                        StudyCostSpec { amount: c.amount, unit: c.unit.clone() },
                        CostToUtilityMap {
                            cost_unit: c.unit,
                            utility_unit: c.utility_unit,
                            utility_per_cost: c.utility_rate,
                        },
                    )
                });
                Prepared::MemberStudy(
                    Study::prepare_member_release_study(
                        &accepted,
                        history,
                        request,
                        worlds,
                        contract(&declaration)?,
                        cost,
                        &ctx,
                    )
                    .map_err(error)?,
                )
            }
        })
    })?;
    Ok(NativePreparedEventProgram { inner })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QuantityWire {
    variable_id: String,
    variable_name: String,
    units: String,
    population_id: String,
    regime_id: String,
    horizon: u32,
    functional_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BridgeWire {
    source: QuantityWire,
    target: QuantityWire,
    #[serde(default)]
    intercept: Option<f64>,
    #[serde(default)]
    slope: Option<f64>,
    statement: String,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ActionWire {
    Now,
    Delay { release: f64 },
    ChangeMark { mark: usize, release: f64 },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DrawWire {
    release: f64,
    window_end: f64,
    paths: usize,
    max_events: usize,
    seed: u64,
}

fn bridge_contract(wire: BridgeWire) -> PyResult<BridgeContract> {
    let declared = |wire: QuantityWire| DeclaredQuantity {
        variable_id: wire.variable_id,
        variable_name: wire.variable_name,
        units: wire.units,
        population_id: wire.population_id,
        regime_id: wire.regime_id,
        horizon: wire.horizon,
        functional_id: wire.functional_id,
    };
    parameter_bridge(
        declared(wire.source),
        declared(wire.target),
        wire.intercept,
        wire.slope,
        &wire.statement,
    )
    .map_err(error)
}

fn release_action(wire: ActionWire) -> ReleaseAction {
    match wire {
        ActionWire::Now => ReleaseAction::Now,
        ActionWire::Delay { release } => ReleaseAction::Delay { release },
        ActionWire::ChangeMark { mark, release } => {
            ReleaseAction::ChangeMark { kind: mark, release }
        }
    }
}

fn release_draw(wire: DrawWire) -> ReleaseDraw {
    ReleaseDraw {
        release: wire.release,
        window_end: wire.window_end,
        paths: wire.paths,
        max_events: wire.max_events,
        seed: wire.seed,
    }
}

type Executed = (Option<EventLaw>, Value, Option<Vec<u8>>, Option<Arc<AcceptedExcitation>>);

fn execute_question(
    plan: &PreparedReleaseQuestion,
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyResult<Executed> {
    let outcome = plan.execute(ctx).map_err(error)?;
    let reading = outcome.reading;
    let (Some(accepted), Some(law)) = (outcome.accepted, outcome.law) else {
        return Ok((None, json!({"reading": reading, "accepted": false}), None, None));
    };
    let mut report = accepted_report(&accepted);
    report["reading"] = json!(reading);
    Ok((Some(law), report, None, Some(Arc::new(accepted))))
}

fn accepted_report(accepted: &AcceptedExcitation) -> Value {
    json!({
        "accepted": true,
        "bridged_direct": accepted.bridged_direct,
        "conditional_direct": accepted.conditional_direct,
        "horizon_descendants": accepted.horizon_descendants,
        "lifetime_descendants": accepted.lifetime_descendants,
        "transported": accepted.transported,
        "structure": accepted.structure,
    })
}

fn prepare_law(
    accepted: Option<&AcceptedExcitation>,
    continuation: Continuation<'_>,
    action: Option<ActionWire>,
    draw: DrawWire,
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyResult<Prepared> {
    let source = accepted.ok_or_else(|| {
        crate::errors::value_err("a release law requires a bridge-accepted excitation")
    })?;
    let draw = release_draw(draw);
    let law = match action {
        Some(action) => {
            Study::prepare_release_law(source, continuation, release_action(action), draw, ctx)
        }
        None => Study::prepare_intervened_law(source, continuation, draw, ctx),
    };
    Ok(Prepared::Law(law.map_err(error)?))
}

const NEEDS_STRUCTURE: &str = "an excitation question needs a declared structure: the discovered \
     graph and its provenance, an equivalence class, a list of graphs with optional weights, a \
     graph posterior, or a cyclic declaration";

/// The members of a compiled question's structure, for inspection.
fn members_json(members: &StructureMembers) -> Value {
    json!({
        "form": members.form(),
        "identity": members.identity().to_hex(),
        "weighted": members.weighted(),
        "truncated": members.truncated(),
        "cyclic_reading": members.cyclic_reading(),
        "members": members.members().iter().map(|member| json!({
            "relation": member.relation(),
            "weight": member.weight(),
            "status": member.status(),
        })).collect::<Vec<_>>(),
    })
}

/// A cyclic system declared by name.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CyclicWire {
    names: Vec<String>,
    directed: Vec<(String, String)>,
    #[serde(default)]
    bidirected: Vec<(String, String)>,
    io_scm: bool,
    scc_product_density: bool,
}

/// The structure a question reads: one graph or class, a list of graphs (with `weights`), a
/// graph posterior, or a cyclic declaration (a mapping). `provenance` cites the search it came
/// from; a single graph without one is a declared structure.
fn declared_structure(
    graph: &Bound<'_, PyAny>,
    provenance: Option<HashMap<String, String>>,
    weights: Option<Vec<f64>>,
) -> PyResult<DeclaredStructure> {
    let provenance = provenance.as_ref().map(structure_provenance).transpose()?.map(Arc::new);
    let cite = |structure: DeclaredStructure| match &provenance {
        Some(provenance) => structure.with_provenance(Arc::clone(provenance)),
        None => structure,
    };
    if let Ok(stack) =
        graph.extract::<PyRef<'_, crate::mechanism_revision_api::DeclaredStructureHandle>>()
    {
        if weights.is_some() {
            return Err(crate::errors::value_err("a stack's structure carries its own weights"));
        }
        return Ok(cite(stack.inner.clone()));
    }
    if let Ok(posterior) = graph.extract::<PyRef<'_, crate::bayesian::PyGraphPosterior>>() {
        if weights.is_some() {
            return Err(crate::errors::value_err("a graph posterior carries its own weights"));
        }
        let names = posterior.names().to_vec();
        return Ok(cite(DeclaredStructure::posterior(posterior.to_rust()?, names)));
    }
    if graph.cast::<pyo3::types::PyDict>().is_ok() {
        if weights.is_some() {
            return Err(crate::errors::value_err("a cyclic declaration carries no weights"));
        }
        let text: String = graph.py().import("json")?.call_method1("dumps", (graph,))?.extract()?;
        let wire: CyclicWire = parse(&text)?;
        return Ok(cite(cyclic_structure(wire)?));
    }
    if let Ok(list) = graph.cast::<pyo3::types::PyList>() {
        let graphs = list.iter().map(|item| accepted_graph(&item)).collect::<PyResult<Vec<_>>>()?;
        return Ok(cite(DeclaredStructure::candidates(graphs, weights)));
    }
    if weights.is_some() {
        return Err(crate::errors::value_err("weights belong to a list of candidate graphs"));
    }
    Ok(cite(DeclaredStructure::graph(accepted_graph(graph)?)))
}

fn cyclic_structure(wire: CyclicWire) -> PyResult<DeclaredStructure> {
    DeclaredStructure::cyclic_named(
        wire.names,
        &wire.directed,
        &wire.bidirected,
        wire.io_scm,
        wire.scc_product_density,
    )
    .map_err(crate::errors::py_err)
}

fn accepted_graph(graph: &Bound<'_, PyAny>) -> PyResult<antecedent::AcceptedGraph> {
    if let Ok(item) = graph.extract::<crate::graphs::Dag>() {
        return bind(antecedent::AcceptedGraph::dag(item.dag), &item.names);
    }
    if let Ok(item) = graph.extract::<crate::graphs::Cpdag>() {
        let graph = antecedent::AcceptedGraph::cpdag(item.cpdag)
            .map_err(|err| crate::errors::value_err(err.to_string()))?;
        return bind(graph, &item.names);
    }
    if let Ok(item) = graph.extract::<crate::graphs::Pag>() {
        return bind(antecedent::AcceptedGraph::pag(item.pag), &item.names);
    }
    if let Ok(item) = graph.extract::<crate::graphs::Admg>() {
        return bind(antecedent::AcceptedGraph::admg(item.admg), &item.names);
    }
    if let Ok(item) = graph.extract::<crate::graphs::TemporalDag>() {
        return bind(antecedent::AcceptedGraph::temporal_dag(item.dag), &item.names);
    }
    if let Ok(item) = graph.extract::<crate::graphs::TemporalCpdag>() {
        let graph = antecedent::AcceptedGraph::temporal_cpdag(item.cpdag)
            .map_err(|err| crate::errors::value_err(err.to_string()))?;
        return bind(graph, &item.names);
    }
    if let Ok(item) = graph.extract::<crate::graphs::TemporalPag>() {
        return bind(antecedent::AcceptedGraph::temporal_pag(item.pag), &item.names);
    }
    if let Ok(item) = graph.extract::<crate::graphs::TemporalAdmg>() {
        return bind(antecedent::AcceptedGraph::temporal_admg(item.graph), &item.names);
    }
    Err(crate::errors::value_err(
        "the structure is not a compiled graph, a list of graphs, a graph posterior or a cyclic \
         declaration",
    ))
}

fn bind(graph: antecedent::AcceptedGraph, names: &[String]) -> PyResult<antecedent::AcceptedGraph> {
    use antecedent::prelude::CausalSchemaBuilder;
    let mut builder = CausalSchemaBuilder::new();
    for name in names {
        builder = builder.continuous(name.as_str()).context();
    }
    let schema = builder.build().map_err(|err| crate::errors::value_err(err.to_string()))?;
    Ok(graph.with_schema(&schema))
}

fn structure_provenance(
    fields: &HashMap<String, String>,
) -> PyResult<antecedent::StructureProvenance> {
    let text = |key: &str| {
        fields.get(key).cloned().ok_or_else(|| {
            crate::errors::value_err(format!("discovery provenance is missing {key}"))
        })
    };
    let digest = |key: &str| -> PyResult<[u8; 32]> {
        let text = text(key)?;
        if text.len() != 64 {
            return Err(crate::errors::value_err("provenance digest fields are 32 bytes of hex"));
        }
        let mut out = [0_u8; 32];
        for (index, chunk) in text.as_bytes().chunks(2).enumerate() {
            let pair = std::str::from_utf8(chunk)
                .map_err(|_| crate::errors::value_err("provenance digest is not hex"))?;
            out[index] = u8::from_str_radix(pair, 16)
                .map_err(|_| crate::errors::value_err("provenance digest is not hex"))?;
        }
        Ok(out)
    };
    let pooling = match (
        fields.get("pooling_method"),
        fields.get("pooled_imputations"),
        fields.get("pooling_source"),
    ) {
        (None, None, None) => None,
        (Some(method), Some(imputations), Some(source)) => Some(antecedent::StructurePooling {
            method: method.clone().into(),
            imputations: imputations
                .parse()
                .map_err(|_| crate::errors::value_err("pooled_imputations is not a count"))?,
            source: source.clone().into(),
        }),
        _ => {
            return Err(crate::errors::value_err(
                "pooling provenance needs a method, an imputation count, and a source",
            ));
        }
    };
    Ok(antecedent::StructureProvenance {
        method: text("method")?.into(),
        inference: text("inference")?.into(),
        discovered_class: text("discovered_class")?.into(),
        query: digest("query")?,
        search_bounds: text("search_bounds")?.into(),
        data_snapshot: digest("data_snapshot")?,
        program: digest("program")?,
        claim: digest("claim")?,
        review: text("review")?.into(),
        resolved_marks: text("resolved_marks")?
            .parse()
            .map_err(|_| crate::errors::value_err("resolved_marks is not a count"))?,
        structure_prior: fields.get("structure_prior").cloned().map(Into::into),
        pooling,
    })
}

#[pyfunction]
fn events_provider_request_id(request: &str) -> PyResult<String> {
    let request: EventForecastRequest = parse(request)?;
    request.provider_request_id().map_err(error)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativePreparedEventProgram>()?;
    module.add_class::<NativeEventResult>()?;
    module.add_function(wrap_pyfunction!(events_prepare, module)?)?;
    module.add_function(wrap_pyfunction!(events_provider_request_id, module)?)?;
    Ok(())
}
