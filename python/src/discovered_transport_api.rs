//! Python bridge for transport across a discovered equivalence class.
//!
//! Python declares a static discovery contract as JSON (variables are positions in the supplied
//! columns), the searched columns, a mean-curve transport query and the selection targets. The
//! discovery, the enumeration of the class, every member's structural verdict and every refusal
//! are Rust's. A scientific refusal comes back as structured JSON for the Python layer to raise
//! as a typed exception; a failure of the discovery algorithm itself raises
//! `CausalDiscoveryError`; a malformed query raises the shared value error.
//!
//! The result is labelled `structural_envelope`: the structural verdict of each member of the
//! class, never a point, an interval or a probability over members.

use crate::NumericColumn;
use std::sync::Arc;

#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
use antecedent::analysis::discovered_transport::{
    DEFAULT_ENVELOPE_MEMBER_BOUND, DiscoveredTransportError, DiscoveredTransportReport,
    DiscoveredTransportRun, EnvelopeStatus, MemberVerdict, discover_and_transport, formula_kind,
    transport_discovered_structure_with_context,
};
use antecedent::analysis::discovered_transport_estimate::{
    DiscoveredTransportEstimate, MemberOutcome, TransportAnswer, TransportEvidence,
    estimate_discovered_transport, verify_discovered_transport_estimate,
};
use antecedent::analysis::discovered_transport_temporal::{
    DiscoveredTemporalTransportReport, TemporalClass, TemporalHorizon,
    estimate_discovered_temporal_transport, transport_discovered_temporal_structure_with_context,
    transport_temporal_class_with_context,
};
use antecedent::analysis::selective_discovery::{DiscoveryOutcome, SelectiveDiscoveryError};
use antecedent::prelude::VariableId;
use antecedent::query::{
    ContinuousDomain, GridSpec, ResponseFunctional, ResponseQuery, TransportQuery,
};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::{Map, Value as Json, json};

use crate::bridge::RefusalJson;
use crate::selective_discovery_api as sd;

const STAGE: &str = "discovered_transport";

type Reply = (Option<String>, Option<String>);

fn status_label(status: EnvelopeStatus) -> &'static str {
    match status {
        EnvelopeStatus::IdentifiedInEveryMember => "identified_in_every_member",
        EnvelopeStatus::NotIdentifiedInEveryMember => "not_identified_in_every_member",
        EnvelopeStatus::MembersDisagree => "members_disagree",
        EnvelopeStatus::Partial => "partial",
    }
}

fn pair_json(a: VariableId, b: VariableId, reason: &str) -> Json {
    json!({ "a": a.raw(), "b": b.raw(), "reason": reason })
}

pub(crate) fn envelope_json(report: &DiscoveredTransportReport) -> Json {
    let envelope = report.envelope();
    let members: Vec<Json> = envelope
        .members()
        .iter()
        .map(|member| {
            let verdict = match &member.verdict {
                MemberVerdict::Identified { rule, formula } => {
                    json!({ "kind": "identified", "rule": rule, "formula": formula_kind(formula) })
                }
                MemberVerdict::NotCertified { reason } => {
                    json!({ "kind": "not_certified", "reason": reason })
                }
                MemberVerdict::MissingEvidence { reason } => {
                    json!({ "kind": "missing_evidence", "reason": reason })
                }
            };
            let edges: Vec<Json> = member
                .directed_edges
                .iter()
                .map(|(parent, child)| json!([parent.raw(), child.raw()]))
                .collect();
            let pairs = |edges: &[(VariableId, VariableId)]| -> Vec<Json> {
                edges.iter().map(|(a, b)| json!([a.raw(), b.raw()])).collect()
            };
            json!({
                "directed_edges": edges,
                "bidirected_edges": pairs(&member.bidirected_edges),
                "confounded_edges": pairs(&member.confounded_edges),
                "verdict": verdict,
            })
        })
        .collect();
    let unresolved: Vec<Json> =
        envelope.unresolved().iter().map(|p| pair_json(p.a, p.b, p.reason)).collect();
    json!({
        "kind": report.kind(),
        "status": status_label(envelope.status()),
        "formulas_agree": envelope.formulas_agree(),
        "enumeration_complete": envelope.enumeration_complete(),
        "member_bound": envelope.member_bound(),
        "identified_members": envelope.identified_members(),
        "members": members,
        "unresolved": unresolved,
        "assumptions": report.assumptions(),
        "selection_targets": report.selection_targets().iter().map(|t| t.raw()).collect::<Vec<_>>(),
        "structure_identity": sd::hex(report.structure_identity()),
        "result_identity": sd::hex(report.result_identity()),
        "identity": sd::hex(report.identity()),
    })
}

/// A refusal as JSON, or the shared value error for a failure that is not a scientific refusal.
pub(crate) fn refusal_of(error: &DiscoveredTransportError) -> PyResult<String> {
    match error {
        DiscoveredTransportError::Refused(refusal) => {
            let external =
                antecedent::analysis::discovered_transport::discovered_transport_refusal(refusal);
            let unresolved: Vec<Json> =
                refusal.unresolved.iter().map(|p| pair_json(p.a, p.b, p.reason)).collect();
            let unknown: Vec<u32> =
                refusal.unknown_selection_targets.iter().map(|t| t.raw()).collect();
            Ok(RefusalJson::new(external.code, STAGE, &external.detail, &refusal.remedy)
                .offending(external.offending.as_deref())
                .remedy(external.remedy)
                .field("unresolved", Json::Array(unresolved))
                .field("exhausted_search_bounds", json!(refusal.exhausted_search_bounds))
                .field("unknown_selection_targets", json!(unknown))
                .field(
                    "member_reasons",
                    Json::Array(
                        refusal
                            .member_reasons
                            .iter()
                            .map(|(index, reason)| json!({ "member": index, "reason": reason }))
                            .collect(),
                    ),
                )
                .json())
        }
        DiscoveredTransportError::Identification(error) => {
            Err(crate::transport_common::error(error.clone()))
        }
        DiscoveredTransportError::Operational(error) => {
            use antecedent::identify::discovered_transport::DiscoveredTransportOperationalKind as K;
            Err(match error.kind {
                K::Cancelled => crate::CausalCancelledError::new_err(error.message.clone()),
                K::Resource => crate::CausalResourceError::new_err(error.message.clone()),
                K::OtherRefused => match error.code {
                    Some(code) => crate::refusal(code, &error.message),
                    None => crate::value_err(&error.message),
                },
            })
        }
        other => Err(crate::value_err(other.to_string())),
    }
}

pub(crate) fn query_of(text: &str) -> PyResult<TransportQuery> {
    let parsed: Json = crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?)
        .map_err(|e| crate::value_err(format!("the query is not valid JSON: {e}")))?;
    let map: &Map<String, Json> =
        parsed.as_object().ok_or_else(|| crate::value_err("a query is a JSON object"))?;
    let id = |key: &str| -> PyResult<VariableId> {
        map.get(key)
            .and_then(Json::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .map(VariableId::from_raw)
            .ok_or_else(|| crate::value_err(format!("query field `{key}` must be a variable")))
    };
    let text_of = |key: &str| -> PyResult<String> {
        map.get(key)
            .and_then(Json::as_str)
            .map(str::to_owned)
            .ok_or_else(|| crate::value_err(format!("query field `{key}` must be text")))
    };
    let grid: Vec<f64> = map
        .get("grid")
        .and_then(Json::as_array)
        .ok_or_else(|| crate::value_err("query field `grid` must be a list of numbers"))?
        .iter()
        .map(|v| v.as_f64().ok_or_else(|| crate::value_err("query field `grid` must be numbers")))
        .collect::<PyResult<_>>()?;
    let experiments: Vec<VariableId> = match map.get("source_experiments") {
        None | Some(Json::Null) => Vec::new(),
        Some(Json::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .map(VariableId::from_raw)
                    .ok_or_else(|| crate::value_err("source_experiments are variables"))
            })
            .collect::<PyResult<_>>()?,
        Some(_) => return Err(crate::value_err("`source_experiments` must be a list")),
    };
    let query = TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: id("outcome")?,
            treatment: ContinuousDomain::new(id("treatment")?, GridSpec::Values(Arc::from(grid))),
        }),
        text_of("source_population")?,
        text_of("target_population")?,
        experiments,
    );
    query.validate().map_err(|e| crate::value_err(e.to_string()))?;
    Ok(query)
}

/// The transport verdict across the class a retained outcome returned.
///
/// Member enumeration runs off the calling thread under the caller's thread count and
/// cancellation. The seed stays fixed: the verdict is structural.
pub(crate) fn across_outcome(
    py: Python<'_>,
    outcome: &DiscoveryOutcome,
    query_json: &str,
    targets: &[u32],
    member_bound: Option<usize>,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Reply> {
    let query = query_of(query_json)?;
    let ids: Vec<VariableId> = targets.iter().copied().map(VariableId::from_raw).collect();
    let bound = member_bound.unwrap_or(DEFAULT_ENVELOPE_MEMBER_BOUND);
    let ctx = crate::py_execution_context_cancel(0, crate::resolve_user_threads(threads), cancel);
    let report = crate::detach_catch(py, || {
        Ok(transport_discovered_structure_with_context(outcome, &ids, &query, bound, &ctx))
    })?;
    match report {
        Ok(report) => Ok((Some(envelope_json(&report).to_string()), None)),
        Err(error) => Ok((None, Some(refusal_of(&error)?))),
    }
}

/// What a discovery-and-transport request returns: the envelope, the refusal, and the
/// discovery (report and outcome) either way.
type RunReply = (Option<String>, Option<String>, Option<String>, Option<String>);

/// Discover on the supplied columns, then request the transport verdict across the class.
///
/// Returns `(envelope, transport_refusal, discovery, discovery_refusal)`. Exactly one of
/// `envelope` and `transport_refusal` is set when discovery ran; `discovery` carries the run
/// report and the retained outcome in both cases.
#[pyfunction]
#[pyo3(signature = (contract_json, names, columns, query_json, selection_targets, member_bound=None, *, threads=None, cancel=None))]
#[allow(clippy::too_many_arguments, reason = "one request: contract, data, query, targets, bound")]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn discovered_transport_run(
    py: Python<'_>,
    contract_json: &str,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    query_json: &str,
    selection_targets: Vec<u32>,
    member_bound: Option<usize>,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<RunReply> {
    let parsed = sd::parse_json(contract_json)?;
    let map = sd::contract_map(&parsed, "static")?;
    let seed = sd::get_u64(map, "seed")?;
    let contract = sd::static_contract(map, names.len())?;
    let query = query_of(query_json)?;
    let ids: Vec<VariableId> = selection_targets.into_iter().map(VariableId::from_raw).collect();
    let bound = member_bound.unwrap_or(DEFAULT_ENVELOPE_MEMBER_BOUND);
    let batch = crate::numeric_columns_to_batch(&names, &columns)?;
    let ctx =
        crate::py_execution_context_cancel(seed, crate::resolve_user_threads(threads), cancel);
    let ran: Result<DiscoveredTransportRun, SelectiveDiscoveryError> =
        crate::detach_catch(py, move || {
            let (data, _): (antecedent::prelude::TabularData, _) =
                crate::discovery_api::tabular_from_batch(&batch)?;
            Ok(discover_and_transport(&contract, &data, &ids, &query, bound, &ctx))
        })?;
    match ran {
        Err(error) => match sd::error_json(&error) {
            Some(refusal) => Ok((None, None, None, Some(refusal))),
            None => Err(crate::CausalDiscoveryError::new_err(error.to_string())),
        },
        Ok(run) => {
            let discovery = sd::discovery_value(
                &sd::report_json(&run.discovery),
                &sd::outcome_json(&run.outcome),
            )?
            .to_string();
            match &run.transport {
                Ok(report) => {
                    Ok((Some(envelope_json(report).to_string()), None, Some(discovery), None))
                }
                Err(error) => Ok((None, Some(refusal_of(error)?), Some(discovery), None)),
            }
        }
    }
}

pub(crate) fn answer_json(answer: &TransportAnswer) -> Json {
    json!({
        "kind": answer.kind.label(),
        "levels": answer
            .levels
            .iter()
            .map(|l| json!({ "level": l.level, "low": l.low, "high": l.high }))
            .collect::<Vec<_>>(),
        "contrast": answer.contrast.map(|(low, high)| json!({ "low": low, "high": high })),
        "expressions_agree": answer.expressions_agree,
        "interval": answer.interval.map(|i| json!({
            "low": i.low,
            "high": i.high,
            "coverage_target": i.coverage_target,
            "calibration": i.calibration,
        })),
        "interval_reason": answer.interval_reason,
    })
}

pub(crate) fn estimate_json(estimate: &DiscoveredTransportEstimate) -> Json {
    let members: Vec<Json> = estimate
        .members()
        .iter()
        .enumerate()
        .map(|(index, member)| match member {
            MemberOutcome::Estimated(e) => json!({
                "member": index,
                "status": "estimated",
                "expression": e.expression,
                "means": e.means,
                "contrast": e.contrast,
            }),
            MemberOutcome::Unidentified { verdict } => {
                json!({ "member": index, "status": "unidentified", "detail": verdict })
            }
            MemberOutcome::Unestimable { detail } => {
                json!({ "member": index, "status": "unestimable", "detail": detail })
            }
        })
        .collect();
    json!({
        "levels": estimate.levels(),
        "members": members,
        "answer": answer_json(estimate.answer()),
        "report_identity": sd::hex(estimate.report_identity()),
        "identity": sd::hex(estimate.identity()),
    })
}

/// `(estimate, transport_refusal, discovery, discovery_refusal, artifact)`.
type EstimateReply =
    (Option<String>, Option<String>, Option<String>, Option<String>, Option<Py<PyBytes>>);

/// Discover on the source columns, enumerate the class, and estimate the transported response
/// from the source and target columns.
///
/// Exactly one of `estimate` and `transport_refusal` is set when discovery ran; `discovery`
/// carries the run report and outcome in both cases, and `artifact` the exported estimate.
#[pyfunction]
#[pyo3(signature = (contract_json, names, source_columns, target_columns, query_json, selection_targets, member_bound=None, bootstrap_replicates=0, *, threads=None, cancel=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "one request: contract, two tables, query, targets, bounds"
)]
#[allow(
    clippy::result_large_err,
    reason = "the error is the library's refusal type, returned once per call; boxing would change its API"
)]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn discovered_transport_estimate_run(
    py: Python<'_>,
    contract_json: &str,
    names: Vec<String>,
    source_columns: Vec<NumericColumn<'_>>,
    target_columns: Vec<NumericColumn<'_>>,
    query_json: &str,
    selection_targets: Vec<u32>,
    member_bound: Option<usize>,
    bootstrap_replicates: u32,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<EstimateReply> {
    type Ran = Result<
        (
            DiscoveredTransportRun,
            Option<Result<(DiscoveredTransportEstimate, Vec<u8>), DiscoveredTransportError>>,
        ),
        SelectiveDiscoveryError,
    >;
    let parsed = sd::parse_json(contract_json)?;
    let map = sd::contract_map(&parsed, "static")?;
    let seed = sd::get_u64(map, "seed")?;
    let contract = sd::static_contract(map, names.len())?;
    let query = query_of(query_json)?;
    let ids: Vec<VariableId> = selection_targets.into_iter().map(VariableId::from_raw).collect();
    let bound = member_bound.unwrap_or(DEFAULT_ENVELOPE_MEMBER_BOUND);
    let source_batch = crate::numeric_columns_to_batch(&names, &source_columns)?;
    let target_batch = crate::numeric_columns_to_batch(&names, &target_columns)?;
    let ctx =
        crate::py_execution_context_cancel(seed, crate::resolve_user_threads(threads), cancel);
    let ran: Ran = crate::detach_catch(py, move || {
        let (source, _): (antecedent::prelude::TabularData, _) =
            crate::discovery_api::tabular_from_batch(&source_batch)?;
        let (target, _): (antecedent::prelude::TabularData, _) =
            crate::discovery_api::tabular_from_batch(&target_batch)?;
        let run = match discover_and_transport(&contract, &source, &ids, &query, bound, &ctx) {
            Ok(run) => run,
            Err(error) => return Ok(Err(error)),
        };
        let estimated = run.transport.as_ref().ok().map(|report| {
            let mut evidence = TransportEvidence::new(&source, &target);
            evidence.bootstrap_replicates = bootstrap_replicates;
            estimate_discovered_transport(report, &query, &evidence, &ctx).and_then(|estimate| {
                let bytes = estimate
                    .export()
                    .map_err(antecedent::analysis::discovered_transport_estimate::discovered_transport_io_failure)?;
                Ok((estimate, bytes))
            })
        });
        Ok(Ok((run, estimated)))
    })?;
    let (run, estimated) = match ran {
        Err(error) => {
            return match sd::error_json(&error) {
                Some(refusal) => Ok((None, None, None, Some(refusal), None)),
                None => Err(crate::CausalDiscoveryError::new_err(error.to_string())),
            };
        }
        Ok(pair) => pair,
    };
    let discovery =
        sd::discovery_value(&sd::report_json(&run.discovery), &sd::outcome_json(&run.outcome))?
            .to_string();
    let refusal_of_run = |error: &DiscoveredTransportError| -> PyResult<Reply> {
        Ok((None, Some(refusal_of(error)?)))
    };
    match (&run.transport, estimated) {
        (Err(error), _) => {
            let (_, refusal) = refusal_of_run(error)?;
            Ok((None, refusal, Some(discovery), None, None))
        }
        (Ok(_), Some(Ok((estimate, bytes)))) => Ok((
            Some(estimate_json(&estimate).to_string()),
            None,
            Some(discovery),
            None,
            Some(PyBytes::new(py, &bytes).unbind()),
        )),
        (Ok(_), Some(Err(error))) => {
            let (_, refusal) = refusal_of_run(&error)?;
            Ok((None, refusal, Some(discovery), None, None))
        }
        (Ok(_), None) => Err(crate::value_err("the transport request produced no result")),
    }
}

/// Replay an exported estimate: consume every member grid and recompute the answer.
///
/// Returns the recomputed answer as JSON; a malformed or forged artifact raises the shared
/// serialization error.
#[pyfunction]
#[pyo3(signature = (artifact, *, seed=0, threads=None, memory_bytes=None, cancel=None))]
fn verify_discovered_transport_estimate_artifact(
    py: Python<'_>,
    artifact: &[u8],
    seed: u64,
    threads: Option<u32>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<String> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let mut ctx =
        crate::py_execution_context_cancel(seed, crate::resolve_user_threads(threads), cancel);
    if memory_bytes.is_some() {
        ctx.set_memory_limit(memory_bytes);
    }
    let verified = crate::detach_catch(py, || {
        verify_discovered_transport_estimate(
            artifact,
            antecedent::estimate::ExactEvaluationLimits::default(),
            &ctx,
        )
        .map_err(crate::transport_common::error)
    })?;
    Ok(json!({
        "answer": answer_json(&verified.answer),
        "report_identity": sd::hex(&verified.report_identity),
        "members": verified.members,
    })
    .to_string())
}

fn lagged_edges_json(
    edges: &[antecedent::analysis::discovered_transport_temporal::LaggedEdge],
) -> Vec<Json> {
    edges.iter().map(|e| json!([e.from.raw(), e.to.raw(), e.lag])).collect()
}

pub(crate) fn temporal_envelope_json(report: &DiscoveredTemporalTransportReport) -> Json {
    let envelope = report.envelope();
    let members: Vec<Json> = envelope
        .members()
        .iter()
        .map(|member| {
            let verdict = match &member.verdict {
                MemberVerdict::Identified { rule, formula } => {
                    json!({ "kind": "identified", "rule": rule, "formula": formula_kind(formula) })
                }
                MemberVerdict::NotCertified { reason } => {
                    json!({ "kind": "not_certified", "reason": reason })
                }
                MemberVerdict::MissingEvidence { reason } => {
                    json!({ "kind": "missing_evidence", "reason": reason })
                }
            };
            json!({
                "directed_edges": lagged_edges_json(&member.directed_edges),
                "bidirected_edges": lagged_edges_json(&member.bidirected_edges),
                "confounded_edges": lagged_edges_json(&member.confounded_edges),
                "verdict": verdict,
            })
        })
        .collect();
    json!({
        "kind": report.kind(),
        "status": status_label(envelope.status()),
        "formulas_agree": envelope.formulas_agree(),
        "enumeration_complete": envelope.enumeration_complete(),
        "member_bound": envelope.member_bound(),
        "identified_members": envelope.identified_members(),
        "members": members,
        "unresolved": envelope.unresolved().iter().map(|p| pair_json(p.a, p.b, p.reason)).collect::<Vec<_>>(),
        "assumptions": report.assumptions(),
        "selection_targets": report.selection_targets().iter().map(|t| t.raw()).collect::<Vec<_>>(),
        "history": envelope.history(),
        "horizon_steps": envelope.horizon_steps(),
        "max_lag": envelope.max_lag(),
        "structure_identity": sd::hex(report.structure_identity()),
        "result_identity": report.result_identity().map(sd::hex),
        "identity": sd::hex(report.identity()),
    })
}

/// The temporal transport verdict across the class a retained temporal outcome returned.
///
/// Member enumeration runs off the calling thread under the caller's thread count and
/// cancellation. The seed stays fixed: the verdict is structural.
pub(crate) fn across_temporal_outcome(
    py: Python<'_>,
    outcome: &DiscoveryOutcome,
    horizon_steps: u32,
    history: Option<u32>,
    query_json: &str,
    targets: &[u32],
    member_bound: Option<usize>,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Reply> {
    let query = query_of(query_json)?;
    let ids: Vec<VariableId> = targets.iter().copied().map(VariableId::from_raw).collect();
    let bound = member_bound.unwrap_or(DEFAULT_ENVELOPE_MEMBER_BOUND);
    let horizon = TemporalHorizon { horizon_steps, history };
    let ctx = crate::py_execution_context_cancel(0, crate::resolve_user_threads(threads), cancel);
    let report = crate::detach_catch(py, || {
        Ok(transport_discovered_temporal_structure_with_context(
            outcome, horizon, &ids, &query, bound, &ctx,
        ))
    })?;
    match report {
        Ok(report) => Ok((Some(temporal_envelope_json(&report).to_string()), None)),
        Err(error) => Ok((None, Some(refusal_of(&error)?))),
    }
}

/// The temporal transport verdict across a temporal graph held in Python (a `TemporalDag`,
/// `TemporalCpdag` or `TemporalPag`), under the caller's identification memory limit and
/// cancellation.
#[pyfunction]
#[pyo3(signature = (graph, horizon_steps, query_json, selection_targets, history=None, member_bound=None, exhausted_search_bounds=0, *, threads=None, cancel=None, memory_bytes=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "one request: graph, query, horizon, bounds, controls"
)]
fn discovered_temporal_graph_transport(
    py: Python<'_>,
    graph: &Bound<'_, PyAny>,
    horizon_steps: u32,
    query_json: &str,
    selection_targets: Vec<u32>,
    history: Option<u32>,
    member_bound: Option<usize>,
    exhausted_search_bounds: usize,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Reply> {
    enum Owned {
        Dag(antecedent::graph::TemporalDag),
        Cpdag(antecedent::graph::TemporalCpdag),
        Pag(antecedent::graph::TemporalPag),
    }
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let query = query_of(query_json)?;
    let ids: Vec<VariableId> = selection_targets.into_iter().map(VariableId::from_raw).collect();
    let bound = member_bound.unwrap_or(DEFAULT_ENVELOPE_MEMBER_BOUND);
    let horizon = TemporalHorizon { horizon_steps, history };
    let owned = if let Ok(dag) = graph.extract::<crate::graphs::TemporalDag>() {
        Owned::Dag(dag.dag.clone())
    } else if let Ok(cpdag) = graph.extract::<crate::graphs::TemporalCpdag>() {
        Owned::Cpdag(cpdag.cpdag.clone())
    } else if let Ok(pag) = graph.extract::<crate::graphs::TemporalPag>() {
        Owned::Pag(pag.pag.clone())
    } else {
        return Err(crate::value_err("graph must be a TemporalDag, TemporalCpdag or TemporalPag"));
    };
    // The verdict is structural: no draw is taken, so the context seed is fixed.
    let ctx = crate::chain_decision_api::context(0, threads, cancel, memory_bytes);
    // Member enumeration is bounded only by the caller's `member_bound`: run it detached.
    let report = crate::detach_catch(py, move || {
        let class = match &owned {
            Owned::Dag(dag) => TemporalClass::Dag(dag),
            Owned::Cpdag(cpdag) => TemporalClass::Cpdag(cpdag),
            Owned::Pag(pag) => TemporalClass::Pag(pag),
        };
        Ok(transport_temporal_class_with_context(
            class,
            exhausted_search_bounds,
            horizon,
            &ids,
            &query,
            bound,
            &ctx,
        ))
    })?;
    match report {
        Ok(report) => Ok((Some(temporal_envelope_json(&report).to_string()), None)),
        Err(error) => Ok((None, Some(refusal_of(&error)?))),
    }
}

/// Discover on the source series, unroll the class at the horizon, and estimate the transported
/// response from the source and target series. Returns
/// `(estimate, transport_refusal, discovery, discovery_refusal, artifact)` like the static run.
#[pyfunction]
#[pyo3(signature = (contract_json, names, source_columns, target_columns, query_json, selection_targets, horizon_steps, history=None, member_bound=None, bootstrap_replicates=0, block_length=None, *, threads=None, cancel=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "one request: contract, two series, query, horizon, bounds"
)]
#[allow(
    clippy::result_large_err,
    reason = "the error is the library's refusal type, returned once per call; boxing would change its API"
)]
fn discovered_temporal_transport_estimate_run(
    py: Python<'_>,
    contract_json: &str,
    names: Vec<String>,
    source_columns: Vec<NumericColumn<'_>>,
    target_columns: Vec<NumericColumn<'_>>,
    query_json: &str,
    selection_targets: Vec<u32>,
    horizon_steps: u32,
    history: Option<u32>,
    member_bound: Option<usize>,
    bootstrap_replicates: u32,
    block_length: Option<u32>,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<EstimateReply> {
    type Ran = Result<
        (
            antecedent::analysis::selective_discovery::DiscoveryOutcome,
            antecedent::analysis::selective_discovery::SelectiveRunReport,
            Result<DiscoveredTemporalTransportReport, DiscoveredTransportError>,
            Option<Result<(DiscoveredTransportEstimate, Vec<u8>), DiscoveredTransportError>>,
        ),
        antecedent::CausalError,
    >;
    let parsed = sd::parse_json(contract_json)?;
    let map = sd::contract_map(&parsed, "temporal")?;
    let seed = sd::get_u64(map, "seed")?;
    let contract = sd::temporal_contract(map, names.len())?;
    let query = query_of(query_json)?;
    let ids: Vec<VariableId> = selection_targets.into_iter().map(VariableId::from_raw).collect();
    let bound = member_bound.unwrap_or(DEFAULT_ENVELOPE_MEMBER_BOUND);
    let source_batch = crate::numeric_columns_to_batch(&names, &source_columns)?;
    let target_batch = crate::numeric_columns_to_batch(&names, &target_columns)?;
    let ctx =
        crate::py_execution_context_cancel(seed, crate::resolve_user_threads(threads), cancel);
    let ran: Ran = crate::detach_catch(py, move || {
        let (series, _): (antecedent::prelude::TimeSeriesData, _) =
            crate::discovery_api::series_from_batch(&source_batch)?;
        let (source, _): (antecedent::prelude::TabularData, _) =
            crate::discovery_api::tabular_from_batch(&source_batch)?;
        let (target, _): (antecedent::prelude::TabularData, _) =
            crate::discovery_api::tabular_from_batch(&target_batch)?;
        let mut session =
            antecedent::analysis::selective_discovery::SelectiveDiscoverySession::temporal_search();
        let discovery = match session.run_temporal(&contract, series, &ctx) {
            Ok(report) => report,
            Err(error) => return Ok(Err(error)),
        };
        let Some(outcome) = session.outcome().cloned() else {
            let refused = SelectiveDiscoveryError::refused(
                antecedent::reason::reason_code!("invalid_argument"),
                antecedent::reason::reason_details::selective_discovery::NOTHING_RETAINED,
                "the discovery run retained no outcome",
            );
            return Ok(Err(antecedent::CausalError::selective_refused(
                antecedent::CausalError::Compile { message: refused.to_string() },
                refused,
            )));
        };
        let transport = transport_discovered_temporal_structure_with_context(
            &outcome,
            TemporalHorizon { horizon_steps, history },
            &ids,
            &query,
            bound,
            &ctx,
        );
        let estimated = transport.as_ref().ok().map(|report| {
            let mut evidence = TransportEvidence::new(&source, &target);
            evidence.bootstrap_replicates = bootstrap_replicates;
            evidence.block_length = block_length;
            estimate_discovered_temporal_transport(report, &query, &evidence, &ctx).and_then(
                |estimate| {
                    let bytes = estimate
                        .export()
                        .map_err(antecedent::analysis::discovered_transport_estimate::discovered_transport_io_failure)?;
                    Ok((estimate, bytes))
                },
            )
        });
        Ok(Ok((outcome, discovery, transport, estimated)))
    })?;
    let (outcome, discovery, transport, estimated) = match ran {
        Err(error) => {
            return match sd::causal_refusal_json(&error) {
                Some(refusal) => Ok((None, None, None, Some(refusal), None)),
                None => Err(sd::causal_failure(error)),
            };
        }
        Ok(parts) => parts,
    };
    let discovery_json =
        sd::discovery_value(&sd::report_json(&discovery), &sd::outcome_json(&outcome))?.to_string();
    match (transport, estimated) {
        (Err(error), _) | (Ok(_), Some(Err(error))) => {
            Ok((None, Some(refusal_of(&error)?), Some(discovery_json), None, None))
        }
        (Ok(_), Some(Ok((estimate, bytes)))) => Ok((
            Some(estimate_json(&estimate).to_string()),
            None,
            Some(discovery_json),
            None,
            Some(PyBytes::new(py, &bytes).unbind()),
        )),
        (Ok(_), None) => Err(crate::value_err("the transport request produced no result")),
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(discovered_transport_run, module)?)?;
    module.add_function(wrap_pyfunction!(discovered_transport_estimate_run, module)?)?;
    module.add_function(wrap_pyfunction!(discovered_temporal_graph_transport, module)?)?;
    module.add_function(wrap_pyfunction!(discovered_temporal_transport_estimate_run, module)?)?;
    module
        .add_function(wrap_pyfunction!(verify_discovered_transport_estimate_artifact, module)?)?;
    Ok(())
}

#[cfg(test)]
mod transport_operational_error_tests {
    use super::{DiscoveredTransportError, refusal_of};
    use antecedent::analysis::discovered_transport_estimate::discovered_transport_io_failure as map_io;
    use antecedent::execution::artifact_io_admission_error;
    use antecedent::identify::{IdentificationBudget, IdentificationError};
    use antecedent::io::IoError;
    use pyo3::prelude::*;

    #[test]
    fn discovered_identification_preserves_cancel_and_budget_exceptions() {
        Python::initialize();
        Python::attach(|py| {
            let cancelled =
                DiscoveredTransportError::Identification(IdentificationError::Cancelled);
            let budget = DiscoveredTransportError::Identification(IdentificationError::Budget {
                budget: IdentificationBudget::Steps,
            });
            assert!(
                refusal_of(&cancelled)
                    .unwrap_err()
                    .is_instance_of::<crate::CausalCancelledError>(py)
            );
            assert!(
                refusal_of(&budget).unwrap_err().is_instance_of::<crate::CausalResourceError>(py)
            );
            let cancelled = map_io(artifact_io_admission_error(true));
            let resource = map_io(artifact_io_admission_error(false));
            let ambiguous = map_io(IoError::Refused {
                code: "transport_budget_cancel",
                message: "unknown stop".into(),
            });
            assert!(
                refusal_of(&cancelled)
                    .unwrap_err()
                    .is_instance_of::<crate::CausalCancelledError>(py)
            );
            assert!(
                refusal_of(&resource).unwrap_err().is_instance_of::<crate::CausalResourceError>(py)
            );
            let ambiguous = refusal_of(&ambiguous).unwrap_err();
            assert!(!ambiguous.is_instance_of::<crate::CausalCancelledError>(py));
            assert!(!ambiguous.is_instance_of::<crate::CausalResourceError>(py));
        });
    }
}
