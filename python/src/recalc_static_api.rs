//! Checked bindings for finite ADMG response and multi-source transport recalculation.
// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::NumericColumn;
use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent::analysis::recalc_receipt::{RecalcRunError, UtilitySpec};
use antecedent::analysis::recalc_static::{
    MzRecalcRequest, MzRecalcSession, StaticRecalcOutcome, StaticResponseRequest,
    StaticResponseSession, execute_mz_with_receipt, execute_static_response_with_receipt,
};
use antecedent::estimate::ExactEvaluationLimits;
use antecedent::execution::SearchLimits;
use antecedent::execution::recalc::{
    Boundary, RecalcCapabilities, RequestSupport, ResumeContext, RetargetSupport, StageIdentities,
};
use antecedent::identify::{MzTransportQuery, ZTransportSourceSpec};
use antecedent::io::recalc_receipt_artifact::{
    CapabilitiesWire, DeclaredStageWire, RecalcReceiptArtifact, ResumeWire, identities_from_wire,
    identities_to_wire, plan_to_wire,
};
use antecedent::io::z_transport_artifact::ZTransportConsumeLimits;
use antecedent::prelude::{ExecutionContext, VariableId};
use pyo3::prelude::*;
use serde::Deserialize;

use crate::graphs::Admg;
use crate::recalc_api::{
    RunPayload, artifact_invalid, bounded_context, counts_wire, invalid, parse_json,
    plan_refusal_json, refusal_json,
};
use crate::recalc_bounds::{check_columns, sequence_item, sequence_len};
use crate::transport_common::{
    RegimeCheck, assignment_from_pairs, frame_named_artifact, parse_law_table, resolve,
};
use crate::transport_interference_api::parse_catalog;
use crate::{detach_catch, py_msg};

/// The kind the Python static response session exports its result under.
const ANALYSIS_RESULT_KIND: &str = "analysis_result";

const MZ_PREFIX: &[u8] = b"ANTECEDENT-MZ-TRANSPORT\x01";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResponseWire {
    treatment: String,
    outcome: String,
    support: Vec<f64>,
    actions: Vec<f64>,
    baseline: usize,
    active: usize,
    benefit_per_unit: f64,
    cost: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceWire {
    population: String,
    controllable: Vec<String>,
    selections: Vec<String>,
    experiment_assignment: BTreeMap<String, f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TransportWire {
    target: String,
    outcomes: Vec<String>,
    treatments: Vec<String>,
    sources: Vec<SourceWire>,
    assignments: Vec<BTreeMap<String, f64>>,
    baseline: usize,
    active: usize,
    benefit_per_unit: f64,
    cost: f64,
    search_operations: usize,
    search_depth: usize,
    evaluation_operations: usize,
    evaluation_depth: usize,
}
pub(crate) fn response_request(
    names: Vec<String>,
    columns: &[NumericColumn<'_>],
    graph: &Admg,
    text: &str,
    ctx: &ExecutionContext,
) -> PyResult<StaticResponseRequest> {
    check_columns(columns, ctx)?;
    let wire: ResponseWire = parse_json(text, "static response")?;
    if names.is_empty()
        || names.len() != columns.len()
        || names.iter().enumerate().any(|(i, n)| n.trim().is_empty() || names[..i].contains(n))
    {
        return Err(invalid(
            antecedent::reason::reason_details::recalc::STATIC_INVALID_DATA,
            "unique named columns required",
        ));
    }
    Ok(StaticResponseRequest {
        treatment: resolve(&names, &wire.treatment)?,
        outcome: resolve(&names, &wire.outcome)?,
        graph: graph.aligned_to_names(&names)?,
        columns: crate::named_f64_columns(names, columns)?.into(),
        support: wire.support,
        actions: wire.actions,
        baseline: wire.baseline,
        active: wire.active,
        utility: UtilitySpec { benefit_per_unit: wire.benefit_per_unit, cost: wire.cost },
    })
}
fn inspect_laws(laws: &Bound<'_, PyAny>, catalog: &Bound<'_, PyAny>) -> PyResult<()> {
    let len = sequence_len(laws, antecedent::reason::reason_details::recalc::STATIC_INVALID_DATA)?;
    let mut cells = 0usize;
    // The bound the exact-law consumer derives from the caller's execution context.
    let max_law_cells =
        ZTransportConsumeLimits::default().cells_per_law(&crate::execution_api::context(0));
    for i in 0..len {
        let law = sequence_item(laws, i)?;
        let probabilities = law.getattr("probabilities")?;
        let n = sequence_len(
            &probabilities,
            antecedent::reason::reason_details::recalc::STATIC_INVALID_DATA,
        )?;
        cells = cells.checked_add(n).ok_or_else(|| resource_limit("law size overflow"))?;
        if cells > max_law_cells {
            return Err(resource_limit(format!(
                "the laws hold {cells} cells, above the {max_law_cells} the execution context \
                 funds; next attempt: raise the composition work limit or the memory limit"
            )));
        }
        let counts = law.getattr("empirical_counts")?;
        if !counts.is_none()
            && sequence_len(
                &counts,
                antecedent::reason::reason_details::recalc::STATIC_INVALID_DATA,
            )? > max_law_cells
        {
            return Err(resource_limit(format!(
                "the empirical counts exceed the {max_law_cells} cells the execution context \
                 funds; next attempt: raise the composition work limit or the memory limit"
            )));
        }
        // The probability-cell budget above bounds the axes and their levels: a law holds one
        // probability per joint cell.
    }
    // The number of environments is validated with the catalog; it has no fixed limit.
    sequence_len(
        &catalog.getattr("environments")?,
        antecedent::reason::reason_details::recalc::MZ_INVALID_REQUEST,
    )?;
    Ok(())
}
/// A refusal of work or memory the caller's execution context does not fund.
fn resource_limit(text: impl AsRef<str>) -> PyErr {
    crate::with_reason_code(
        crate::CausalResourceError::new_err(format!(
            "{}: {}",
            antecedent::reason::reason_details::recalc::WORK_LIMIT_EXCEEDED,
            text.as_ref()
        )),
        antecedent::reason::reason_code!("execution_resource_limit"),
    )
}
fn transport_request(
    graph: &Admg,
    catalog: &Bound<'_, PyAny>,
    laws: &Bound<'_, PyAny>,
    text: &str,
) -> PyResult<MzRecalcRequest> {
    let wire: TransportWire = parse_json(text, "multi-source request")?;
    // The declared search and evaluation operations are work: they are admitted against the
    // recursion and composition work limits of the caller's execution context. The declared
    // depths are the caller's recursion bounds, and the number of sources is charged to the
    // search, so neither carries a fixed limit.
    let context = crate::execution_api::context(0);
    let search = u64::try_from(wire.search_operations).unwrap_or(u64::MAX);
    let evaluation = u64::try_from(wire.evaluation_operations).unwrap_or(u64::MAX);
    if search > context.id_work_limit() || evaluation > context.composition_work_limit() {
        return Err(resource_limit(format!(
            "the request declares {search} search operations and {evaluation} evaluation \
             operations; the execution context funds {} and {}; next attempt: declare fewer \
             operations or raise the id and composition work limits",
            context.id_work_limit(),
            context.composition_work_limit()
        )));
    }
    inspect_laws(laws, catalog)?;
    let ids = |names: &[String]| -> PyResult<Arc<[VariableId]>> {
        names.iter().map(|n| resolve(&graph.names, n)).collect::<PyResult<Vec<_>>>().map(Arc::from)
    };
    let sources = wire
        .sources
        .into_iter()
        .map(|source| -> PyResult<_> {
            Ok(ZTransportSourceSpec {
                population: source.population.into(),
                controllable: ids(&source.controllable)?,
                selection_targets: ids(&source.selections)?,
                experiment_assignment: source
                    .experiment_assignment
                    .into_iter()
                    .map(|(name, value)| {
                        Ok(antecedent::query::InterventionAssignment {
                            variable: resolve(&graph.names, &name)?,
                            value: antecedent::prelude::Value::f64(value),
                        })
                    })
                    .collect::<PyResult<Vec<_>>>()?
                    .into(),
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let catalog = parse_catalog(catalog, graph)?;
    let tables =
        (0..sequence_len(laws, antecedent::reason::reason_details::recalc::STATIC_INVALID_DATA)?)
            .map(|i| {
                parse_law_table(&sequence_item(laws, i)?, &catalog, graph, RegimeCheck::Strict)
            })
            .collect::<PyResult<Vec<_>>>()?;
    let max_support_rows =
        ZTransportConsumeLimits::default().support_rows(&crate::execution_api::context(0));
    let data = antecedent::estimate::ExactTransportData::try_new(tables, max_support_rows)
        .map_err(crate::transport_common::error)?;
    Ok(MzRecalcRequest {
        graph: graph.aligned_to_names(&graph.names)?,
        variable_names: graph.names.clone(),
        query: MzTransportQuery {
            outcomes: ids(&wire.outcomes)?,
            treatments: ids(&wire.treatments)?,
            target: wire.target.into(),
            sources: sources.into(),
        },
        catalog,
        data,
        requests: wire
            .assignments
            .into_iter()
            .map(|assignment| assignment_from_pairs(&graph.names, assignment))
            .collect::<PyResult<Vec<_>>>()?,
        search: SearchLimits { operations: wire.search_operations, depth: wire.search_depth },
        limits: ExactEvaluationLimits {
            operations: wire.evaluation_operations,
            depth: wire.evaluation_depth,
        },
        baseline: wire.baseline,
        active: wire.active,
        utility: UtilitySpec { benefit_per_unit: wire.benefit_per_unit, cost: wire.cost },
    })
}
fn caps(boundary: Boundary) -> RecalcCapabilities {
    RecalcCapabilities {
        boundary,
        request: RequestSupport::OnGrid,
        retarget: RetargetSupport::NotDeclared,
    }
}
fn resume(previous: &str, resume: &str) -> PyResult<(StageIdentities, ResumeContext)> {
    let ids: Vec<DeclaredStageWire> = parse_json(previous, "previous")?;
    let ids = identities_from_wire(&ids).map_err(|e| artifact_invalid(&e))?;
    let wire: ResumeWire = parse_json(resume, "resume")?;
    Ok((
        ids,
        ResumeContext {
            portable_fit: wire.portable_fit,
            portable_scores: wire.portable_scores,
            supplied_data: wire.supplied_data,
            supplied_provider: wire.supplied_provider,
            scores_snapshot_bound: wire.scores_snapshot_bound,
        },
    ))
}
pub(crate) fn static_error(error: &RecalcRunError) -> String {
    match error {
        RecalcRunError::Refused(plan) => plan_refusal_json(plan),
        RecalcRunError::NoLiveState(stage) => refusal_json(
            antecedent::reason::reason_code!("score_table_unavailable"),
            &stage.label(),
            antecedent::reason::reason_details::recalc::NO_LIVE_STATE,
            Some(&stage.label()),
            None,
            &error.to_string(),
            None,
        ),
        RecalcRunError::Request(detail) => {
            let detail = detail.as_str();
            let (code, stage) = match detail {
                antecedent::reason::reason_details::recalc::CANCELLED => {
                    (antecedent::reason::reason_code!("cancelled_no_claim"), "score_artifact")
                }
                antecedent::reason::reason_details::recalc::STATIC_ACTION_OUT_OF_SUPPORT
                | antecedent::reason::reason_details::recalc::MZ_ACTION_OUT_OF_SUPPORT => {
                    (antecedent::reason::reason_code!("route_not_supported"), "treatment_grid")
                }
                antecedent::reason::reason_details::recalc::STATIC_INVALID_QUERY
                | antecedent::reason::reason_details::recalc::STATIC_INVALID_CONTRAST
                | antecedent::reason::reason_details::recalc::MZ_INVALID_REQUEST => {
                    (antecedent::reason::reason_code!("invalid_argument"), "query")
                }
                antecedent::reason::reason_details::recalc::STATIC_GRAPH_UNSUPPORTED => {
                    (antecedent::reason::reason_code!("route_not_supported"), "graph")
                }
                antecedent::reason::reason_details::recalc::STATIC_INVALID_DATA => {
                    (antecedent::reason::reason_code!("invalid_argument"), "data_snapshot")
                }
                antecedent::reason::reason_details::recalc::STATIC_REQUIRED_FACTOR_MISSING => {
                    (antecedent::reason::reason_code!("route_not_supported"), "score_artifact")
                }
                antecedent::reason::reason_details::recalc::MEMORY_BUDGET_EXCEEDED => {
                    (antecedent::reason::reason_code!("execution_resource_limit"), "score_artifact")
                }
                _ => (antecedent::reason::reason_code!("invalid_argument"), "score_artifact"),
            };
            refusal_json(code, stage, detail, None, None, &error.to_string(), None)
        }
        RecalcRunError::Execution(cause) => {
            use antecedent::CausalError;
            use antecedent::identify::IdentificationError;
            use antecedent::io::IoError;
            let (code, detail, stage) = match cause.peeled() {
                CausalError::Estimate(
                    antecedent::estimate::EstimationError::Refused { code, .. }
                    | antecedent::estimate::EstimationError::RefusedWithFields { code, .. },
                ) if *code == "invalid_argument" => (
                    antecedent::reason::reason_code!("invalid_argument"),
                    antecedent::reason::reason_details::recalc::STATIC_INVALID_FACTOR,
                    "score_artifact",
                ),
                CausalError::Estimate(
                    antecedent::estimate::EstimationError::Refused { code, .. }
                    | antecedent::estimate::EstimationError::RefusedWithFields { code, .. },
                ) if *code == "cancelled_no_claim" => (
                    antecedent::reason::reason_code!("cancelled_no_claim"),
                    antecedent::reason::reason_details::recalc::CANCELLED,
                    "score_artifact",
                ),
                CausalError::Serialization(IoError::Refused { code, .. })
                    if *code == "transport_missing_evidence" =>
                {
                    (
                        antecedent::reason::reason_code!("transport_missing_evidence"),
                        antecedent::reason::reason_details::recalc::STATIC_TRANSPORT_MISSING_EVIDENCE,
                        "identification",
                    )
                }
                CausalError::Serialization(IoError::Refused { code, .. })
                    if *code == "transport_not_certified" =>
                {
                    (
                        antecedent::reason::reason_code!("transport_not_certified"),
                        antecedent::reason::reason_details::recalc::STATIC_TRANSPORT_NOT_CERTIFIED,
                        "identification",
                    )
                }
                CausalError::Serialization(IoError::Refused { code, .. })
                    if *code == "transport_budget_cancel" =>
                {
                    (
                        antecedent::reason::reason_code!("transport_budget_cancel"),
                        antecedent::reason::reason_details::recalc::STATIC_TRANSPORT_BUDGET_CANCEL,
                        "identification",
                    )
                }
                CausalError::Serialization(IoError::Refused { code, .. })
                    if *code == "cancelled_no_claim" =>
                {
                    (
                        antecedent::reason::reason_code!("cancelled_no_claim"),
                        antecedent::reason::reason_details::recalc::CANCELLED,
                        "score_artifact",
                    )
                }
                CausalError::Serialization(IoError::Refused { code, .. })
                    if *code == "invalid_argument" =>
                {
                    (
                        antecedent::reason::reason_code!("invalid_argument"),
                        antecedent::reason::reason_details::recalc::STATIC_INVALID_FACTOR,
                        "score_artifact",
                    )
                }
                CausalError::Serialization(IoError::Refused { code, .. })
                    if *code == "execution_resource_limit" =>
                {
                    (
                        antecedent::reason::reason_code!("execution_resource_limit"),
                        antecedent::reason::reason_details::recalc::WORK_LIMIT_EXCEEDED,
                        "score_artifact",
                    )
                }
                CausalError::Serialization(IoError::Refused { code, .. })
                    if *code == "transport_numerical_failure" =>
                {
                    (
                        antecedent::reason::reason_code!("transport_numerical_failure"),
                        antecedent::reason::reason_details::recalc::STATIC_TRANSPORT_NUMERICAL_FAILURE,
                        "score_artifact",
                    )
                }
                CausalError::Serialization(IoError::Refused { code, .. })
                    if *code == "transport_unsupported_evaluator" =>
                {
                    (
                        antecedent::reason::reason_code!("transport_unsupported_evaluator"),
                        antecedent::reason::reason_details::recalc::STATIC_TRANSPORT_UNSUPPORTED_EVALUATOR,
                        "score_artifact",
                    )
                }
                CausalError::NotIdentified { .. } => (
                    antecedent::reason::reason_code!("effect_not_identified"),
                    antecedent::reason::reason_details::recalc::STATIC_NOT_IDENTIFIED,
                    "identification",
                ),
                CausalError::Identify(IdentificationError::MissingEvidence { .. }) => (
                    antecedent::reason::reason_code!("transport_missing_evidence"),
                    antecedent::reason::reason_details::recalc::STATIC_TRANSPORT_MISSING_EVIDENCE,
                    "identification",
                ),
                CausalError::Identify(
                    IdentificationError::NotCertified { .. }
                    | IdentificationError::InvalidDerivation { .. },
                ) => (
                    antecedent::reason::reason_code!("transport_not_certified"),
                    antecedent::reason::reason_details::recalc::STATIC_TRANSPORT_NOT_CERTIFIED,
                    "identification",
                ),
                CausalError::Identify(
                    IdentificationError::Cancelled | IdentificationError::Budget { .. },
                ) => (
                    antecedent::reason::reason_code!("transport_budget_cancel"),
                    antecedent::reason::reason_details::recalc::STATIC_TRANSPORT_BUDGET_CANCEL,
                    "identification",
                ),
                CausalError::Serialization(IoError::Refused { code, .. })
                    if *code == "transport_missing_provider" =>
                {
                    (
                        antecedent::reason::reason_code!("transport_missing_provider"),
                        antecedent::reason::reason_details::recalc::STATIC_TRANSPORT_MISSING_PROVIDER,
                        "score_artifact",
                    )
                }
                CausalError::Serialization(IoError::Refused { code, .. })
                    if *code == "transport_support_failure" =>
                {
                    (
                        antecedent::reason::reason_code!("transport_support_failure"),
                        antecedent::reason::reason_details::recalc::STATIC_TRANSPORT_SUPPORT_FAILURE,
                        "score_artifact",
                    )
                }
                CausalError::Serialization(IoError::Refused { code, .. })
                    if *code == "transport_proven_non_transportable" =>
                {
                    (
                        antecedent::reason::reason_code!("transport_proven_non_transportable"),
                        antecedent::reason::reason_details::recalc::STATIC_TRANSPORT_NON_TRANSPORTABLE,
                        "identification",
                    )
                }
                _ => (
                    antecedent::reason::reason_code!("route_not_supported"),
                    antecedent::reason::reason_details::recalc::STATIC_ENGINE_REFUSED,
                    "score_artifact",
                ),
            };
            refusal_json(code, stage, detail, None, None, &cause.to_string(), None)
        }
        RecalcRunError::Receipt(_) => refusal_json(
            antecedent::reason::reason_code!("invalid_argument"),
            "score_artifact",
            antecedent::reason::reason_details::recalc::STATIC_RECEIPT_INVALID,
            None,
            None,
            &error.to_string(),
            None,
        ),
    }
}
fn payload(
    previous: &StageIdentities,
    requested: &StageIdentities,
    capabilities: &RecalcCapabilities,
    outcome: StaticRecalcOutcome,
) -> PyResult<RunPayload> {
    let counts = outcome
        .receipt
        .entries()
        .iter()
        .map(|e| (e.stage, counts_wire(&e.counts)))
        .collect::<BTreeMap<_, _>>();
    let artifact =
        RecalcReceiptArtifact::seal(previous, requested, capabilities, &counts).map_err(py_msg)?;
    if artifact.plan() != &outcome.plan {
        return Err(py_msg("static receipt differs from executed plan"));
    }
    let bytes = artifact
        .to_bytes(&format!("recalc-static-{}", &artifact.receipt_identity()[..16]))
        .map_err(py_msg)?;
    let bytes = crate::recalc_family_api::receipt_container(artifact.receipt_identity(), &bytes)?;
    let json = serde_json::json!({"plan":plan_to_wire(&outcome.plan),"receipt":artifact.meta(),"means":outcome.means,"contrast":outcome.contrast,"decision":{"net_benefit":outcome.decision.net_benefit,"treat":outcome.decision.treat}});
    Ok((Some(json.to_string()), Some(bytes), None))
}

#[pyclass(name = "StaticResponseSessionHandle")]
pub(crate) struct PyStaticSession {
    inner: StaticResponseSession,
}
impl PyStaticSession {
    pub(crate) fn clone_native(&self) -> StaticResponseSession {
        self.inner.clone()
    }
}
#[pymethods]
impl PyStaticSession {
    #[new]
    fn new() -> Self {
        Self { inner: StaticResponseSession::new() }
    }
    #[staticmethod]
    fn resume(previous_json: &str, resume_json: &str) -> PyResult<Self> {
        let (ids, context) = resume(previous_json, resume_json)?;
        Ok(Self { inner: StaticResponseSession::resume(ids, context) })
    }
    fn is_live(&self) -> bool {
        self.inner.is_live()
    }
    fn response(&self) -> PyResult<Option<crate::response_api::ResponseAnalysisResult>> {
        let (Some(result), Some(prepared), Some(ctx)) =
            (self.inner.result(), self.inner.prepared(), self.inner.producing_context())
        else {
            return Ok(None);
        };
        let names = prepared
            .schema()
            .variables()
            .iter()
            .map(|variable| variable.name.to_string())
            .collect::<Vec<_>>();
        crate::prepared_api::response_from_retained(&names, result, prepared, ctx).map(Some)
    }

    fn identities_json(&self) -> PyResult<String> {
        serde_json::to_string(&identities_to_wire(self.inner.identities())).map_err(py_msg)
    }
    fn capabilities_json(&self) -> PyResult<String> {
        serde_json::to_string(&CapabilitiesWire::from_capabilities(&caps(self.inner.boundary())))
            .map_err(py_msg)
    }
    #[pyo3(signature=(names,columns,graph,specification,*,seed=1,threads=None,memory_limit_bytes=None,cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &self,
        names: Vec<String>,
        columns: Vec<NumericColumn<'_>>,
        graph: PyRef<'_, Admg>,
        specification: &str,
        seed: u64,
        threads: Option<u32>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        let ctx = bounded_context(seed, threads, memory_limit_bytes, cancel);
        let request = response_request(names, &columns, &graph, specification, &ctx)?;
        serde_json::to_string(&plan_to_wire(&self.inner.plan(&request, &ctx))).map_err(py_msg)
    }
    #[pyo3(signature=(names,columns,graph,specification,*,seed=1,threads=None,memory_limit_bytes=None,cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn execute(
        &mut self,
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<NumericColumn<'_>>,
        graph: PyRef<'_, Admg>,
        specification: &str,
        seed: u64,
        threads: Option<u32>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<RunPayload> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        let ctx = bounded_context(seed, threads, memory_limit_bytes, cancel);
        let request = response_request(names, &columns, &graph, specification, &ctx)?;
        drop(columns);
        let previous = self.inner.identities().clone();
        let capabilities = caps(self.inner.boundary());
        let session = &mut self.inner;
        let ran = detach_catch(py, move || {
            let ran = execute_static_response_with_receipt(session, &request, &ctx);
            Ok(ran)
        })?;
        match ran {
            Ok(outcome) => payload(&previous, self.inner.identities(), &capabilities, outcome),
            Err(error) => Ok((None, None, Some(static_error(&error)))),
        }
    }
    #[pyo3(signature=(*,seed=1,threads=None,cancel=None))]
    fn export_result(
        &self,
        py: Python<'_>,
        seed: u64,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<(Option<Vec<u8>>, Option<String>)> {
        let ctx = bounded_context(seed, threads, None, cancel);
        detach_catch(py, || match self.inner.export_result(&ctx) {
            Ok(bytes) => {
                // The exported analysis result retains no program, claim or snapshot of its own.
                let identity = serde_json::json!({
                    "claim_id": null,
                    "data_snapshot_id": null,
                    "program_id": null,
                });
                let container =
                    crate::bridge::family_output(ANALYSIS_RESULT_KIND, &identity, &bytes)?;
                Ok((Some(container), None))
            }
            Err(error) => Ok((None, Some(static_error(&error)))),
        })
    }
}
#[pyclass(name = "MultiSourceSessionHandle")]
struct PyMzSession {
    inner: MzRecalcSession,
    names: Vec<String>,
}
#[pymethods]
impl PyMzSession {
    #[new]
    fn new() -> Self {
        Self { inner: MzRecalcSession::new(), names: Vec::new() }
    }
    #[staticmethod]
    fn resume(previous_json: &str, resume_json: &str) -> PyResult<Self> {
        let (ids, context) = resume(previous_json, resume_json)?;
        Ok(Self { inner: MzRecalcSession::resume(ids, context), names: Vec::new() })
    }
    fn is_live(&self) -> bool {
        self.inner.is_live()
    }
    fn identities_json(&self) -> PyResult<String> {
        serde_json::to_string(&identities_to_wire(self.inner.identities())).map_err(py_msg)
    }
    fn capabilities_json(&self) -> PyResult<String> {
        serde_json::to_string(&CapabilitiesWire::from_capabilities(&caps(self.inner.boundary())))
            .map_err(py_msg)
    }
    #[pyo3(signature=(graph,catalog,laws,specification,*,seed=1,threads=None,memory_limit_bytes=None,cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &self,
        graph: PyRef<'_, Admg>,
        catalog: &Bound<'_, PyAny>,
        laws: &Bound<'_, PyAny>,
        specification: &str,
        seed: u64,
        threads: Option<u32>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        let request = transport_request(&graph, catalog, laws, specification)?;
        let ctx = bounded_context(seed, threads, memory_limit_bytes, cancel);
        serde_json::to_string(&plan_to_wire(&self.inner.plan(&request, &ctx))).map_err(py_msg)
    }
    #[pyo3(signature=(graph,catalog,laws,specification,*,seed=1,threads=None,memory_limit_bytes=None,cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn execute(
        &mut self,
        py: Python<'_>,
        graph: PyRef<'_, Admg>,
        catalog: &Bound<'_, PyAny>,
        laws: &Bound<'_, PyAny>,
        specification: &str,
        seed: u64,
        threads: Option<u32>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<RunPayload> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        let request = transport_request(&graph, catalog, laws, specification)?;
        let names = request.variable_names.clone();
        let previous = self.inner.identities().clone();
        let capabilities = caps(self.inner.boundary());
        let session = &mut self.inner;
        let ctx = bounded_context(seed, threads, memory_limit_bytes, cancel);
        let ran = detach_catch(py, move || {
            let ran = execute_mz_with_receipt(session, &request, &ctx);
            Ok(ran)
        })?;
        match ran {
            Ok(outcome) => {
                self.names = names;
                payload(&previous, self.inner.identities(), &capabilities, outcome)
            }
            Err(error) => Ok((None, None, Some(static_error(&error)))),
        }
    }
    #[pyo3(signature=(*,seed=1,threads=None,cancel=None))]
    fn export_result(
        &self,
        py: Python<'_>,
        seed: u64,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<(Option<Vec<u8>>, Option<String>)> {
        let ctx = bounded_context(seed, threads, None, cancel);
        detach_catch(py, || match self.inner.export_result(&ctx) {
            Ok(bytes) => {
                let framed = frame_named_artifact(MZ_PREFIX, &self.names, bytes)?;
                let container = crate::transport_common::export_framed(
                    MZ_PREFIX,
                    &serde_json::Value::Null,
                    &framed,
                )?;
                Ok((Some(container), None))
            }
            Err(error) => Ok((None, Some(static_error(&error)))),
        })
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyStaticSession>()?;
    module.add_class::<PyMzSession>()
}
