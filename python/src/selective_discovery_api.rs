//! Python bridge for selective discovery.
//!
//! Python declares a contract as JSON (variables are positions in the supplied columns) and
//! passes the searched columns. The statistic store, the stage plan, the algorithms, the
//! work counters, the portable state and every refusal are Rust's. A refusal comes back as
//! structured JSON for the Python layer to raise as a typed exception; a failure of the
//! discovery algorithm itself (data, test, graph, cancellation) raises `CausalDiscoveryError`.
//!
//! No recovery, error-control or interval statement is produced.

mod compiled;
mod per_population;
mod sample_split;

use crate::NumericColumn;
use antecedent::CausalError;
use antecedent::analysis::composition_verification::{CompositionGraph, GraphError};
use antecedent::analysis::evidence_ledger::{SourceDeclaration, SourceId};
use antecedent::analysis::per_population_discovery::{
    PerPopulationDiscovery, PerPopulationReport, add_per_population_claims,
    request_selection_targets_from_differences,
};
use antecedent::analysis::sample_split_analysis::{
    AnalysisBinding, AnalysisEffectRequest, SplitAnalysisEffect, SplitDiscovery, SplitRule,
    discover_on_split, split_evidence_sources,
};
use antecedent::analysis::sample_split_effect::{SplitEffect, estimate_effect_on_split};
use antecedent::analysis::sample_split_parent_set_effect::{
    Knowledge, ParentSetEffect, ParentSetOptions, Transformation, estimate_parent_set_effect,
    estimate_parent_set_effect_with_knowledge,
};
use antecedent::analysis::selective_discovery::{
    CiTestSpec, DeclaredCompletion, DiscoveredStructure, DiscoveredStructureRefusal,
    DiscoveryClaimKeys, DiscoveryOutcome, DiscoveryPlan, DiscoverySnapshot, FixedKind,
    FixedStatement, GraphAcceptance, NativeResult, PortableDiscoveryState, ScopeJustification,
    ScopeReceipt, ScopedDiscoveryContract, SelectiveDiscoveryError, SelectiveDiscoverySession,
    SelectiveRunReport, StageDecision, StaticAlgorithm, StaticDiscoveryContract,
    StaticSelectiveDiscovery, TemporalAlgorithm, TemporalDiscoveryContract, WorkUnits,
    accepted_graph_stage_identity, add_discovery_claims, check_scope_independence,
    discovered_graph_source, discovered_structure_refusal, discovery_data_source,
    discovery_rows_source, request_selection_diagram, scoped_static_search,
};
use antecedent::contract::evidence_ledger::parse_digest_hex;
use antecedent::data::{OwnedColumnarStorage, TableView, ValidityBitmap};
use antecedent::discovery::constraints::{CiMaskType, DiscoveryConstraints};
use antecedent::discovery::selective::{
    request_downstream_interval, request_recovery_claim, request_score_search_reuse,
};
use antecedent::discovery::{BackgroundKnowledge, LaggedLink};
use antecedent::graph::Lag;
use antecedent::inference::{FdrAdjustment, MultipleTestingMethod, SignificanceMethod};
use antecedent::io::selective_discovery_artifact::{
    SelectiveDiscoveryArtifact, SelectiveDiscoveryArtifactError,
};
use antecedent::prelude::{TabularData, TimeSeriesData, VariableId};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::{Map, Value as Json, json};

use crate::evidence_ledger_api::{EvidenceLedgerHandle, declaration_json};

const STAGE: &str = "selective_discovery";

// ---------------------------------------------------------------------------
// Refusals as data.
// ---------------------------------------------------------------------------

pub(crate) fn refusal_json(
    code: &str,
    stage: &str,
    detail: &str,
    message: &str,
    remedy: &str,
) -> String {
    crate::bridge::compact_refusal_json(code, stage, detail, message, Some(remedy))
}

pub(crate) fn error_json(error: &SelectiveDiscoveryError) -> Option<String> {
    match error {
        SelectiveDiscoveryError::Refused { code, detail, remedy } => {
            Some(refusal_json(code, STAGE, detail, remedy, remedy))
        }
        _ => None,
    }
}

/// The saved-study kind of a selective-discovery state.
const ARTIFACT_KIND: &str = "selective_discovery_v1";

/// The artifact a saved container holds, refused as the container reader refuses it.
pub(crate) fn family_artifact(container: &[u8]) -> Result<Vec<u8>, String> {
    crate::bridge::family_input_io(container, ARTIFACT_KIND).map_err(|error| {
        refusal_json(
            error.reason_code().unwrap_or(antecedent::reason::reason_code!("invalid_argument")),
            STAGE,
            error.reason_detail().unwrap_or(
                antecedent::reason::reason_details::selective_discovery::ARTIFACT_INVALID,
            ),
            &error.to_string(),
            "supply an intact selective_discovery_v1 artifact",
        )
    })
}

fn artifact_refusal(error: &SelectiveDiscoveryArtifactError) -> String {
    match error.refusal() {
        Some((code, detail, message)) => refusal_json(code, STAGE, &detail, &message, &message),
        None => refusal_json(
            antecedent::reason::reason_code!("invalid_argument"),
            STAGE,
            antecedent::reason::reason_details::selective_discovery::ARTIFACT_INVALID,
            &error.to_string(),
            "supply an intact selective_discovery_v1 artifact",
        ),
    }
}

fn structure_refusal(refusal: &DiscoveredStructureRefusal) -> String {
    let edges: Vec<Json> = refusal
        .unresolved_edges
        .iter()
        .map(|u| {
            json!({
                "a": u.edge.a.label(),
                "b": u.edge.b.label(),
                "at_a": u.edge.at_a.as_str(),
                "at_b": u.edge.at_b.as_str(),
                "reason": u.reason,
            })
        })
        .collect();
    let external = discovered_structure_refusal(refusal);
    json!({
        "code": external.code,
        "stage": external.stage,
        "detail": external.detail,
        "message": refusal.remedy,
        "offending": external.offending,
        "remedy": refusal.remedy,
        "unresolved_edges": edges,
        "bounded_search_receipts": refusal.bounded_search_receipts,
    })
    .to_string()
}

fn discovery_failure(error: &SelectiveDiscoveryError) -> PyErr {
    crate::CausalDiscoveryError::new_err(error.to_string())
}

type Reply = PyResult<(Option<String>, Option<String>)>;

fn reply(result: Result<String, SelectiveDiscoveryError>) -> Reply {
    match result {
        Ok(json) => Ok((Some(json), None)),
        Err(error) => match error_json(&error) {
            Some(refusal) => Ok((None, Some(refusal))),
            None => Err(discovery_failure(&error)),
        },
    }
}

/// The refusal JSON of a selective search the route refused with a typed record.
pub(crate) fn causal_refusal_json(error: &CausalError) -> Option<String> {
    error.selective_refusal().and_then(error_json)
}

/// The Python failure of a selective search that did not refuse: an algorithm failure, a
/// resource limit or a cancellation raises `CausalDiscoveryError`.
pub(crate) fn causal_failure(error: CausalError) -> PyErr {
    match error.peeled() {
        CausalError::Discovery(_)
        | CausalError::Cancelled { .. }
        | CausalError::Resource { .. } => crate::CausalDiscoveryError::new_err(error.to_string()),
        _ => crate::py_err(error),
    }
}

fn causal_reply(result: Result<String, CausalError>) -> Reply {
    match result {
        Ok(json) => Ok((Some(json), None)),
        Err(error) => match causal_refusal_json(&error) {
            Some(refusal) => Ok((None, Some(refusal))),
            None => Err(causal_failure(error)),
        },
    }
}

// ---------------------------------------------------------------------------
// Declarations.
// ---------------------------------------------------------------------------

pub(crate) fn input_err(message: impl AsRef<str>) -> PyErr {
    crate::value_err(message)
}

fn field<'a>(map: &'a Map<String, Json>, key: &str) -> Option<&'a Json> {
    map.get(key).filter(|v| !v.is_null())
}

pub(crate) fn get_u64(map: &Map<String, Json>, key: &str) -> PyResult<u64> {
    field(map, key)
        .and_then(Json::as_u64)
        .ok_or_else(|| input_err(format!("field `{key}` must be an unsigned integer")))
}

fn opt_usize(map: &Map<String, Json>, key: &str) -> PyResult<Option<usize>> {
    match field(map, key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| input_err(format!("field `{key}` must be an unsigned integer"))),
    }
}

fn opt_u32(map: &Map<String, Json>, key: &str) -> PyResult<Option<u32>> {
    match opt_usize(map, key)? {
        None => Ok(None),
        Some(n) => {
            u32::try_from(n).map(Some).map_err(|_| input_err(format!("field `{key}` is too large")))
        }
    }
}

fn get_text(map: &Map<String, Json>, key: &str) -> PyResult<String> {
    field(map, key)
        .and_then(Json::as_str)
        .map(str::to_owned)
        .ok_or_else(|| input_err(format!("field `{key}` must be a string")))
}

fn id_of(value: &Json, what: &str) -> PyResult<u32> {
    value
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| input_err(format!("{what} must be an unsigned integer")))
}

fn links(value: Option<&Json>) -> PyResult<Option<std::sync::Arc<[LaggedLink]>>> {
    let Some(value) = value.filter(|v| !v.is_null()) else { return Ok(None) };
    let items = value.as_array().ok_or_else(|| input_err("links must be a list"))?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let parts = item
            .as_array()
            .filter(|p| p.len() == 4)
            .ok_or_else(|| input_err("a link is [source, source_lag, target, target_lag]"))?;
        out.push(LaggedLink {
            source: VariableId::from_raw(id_of(&parts[0], "link source")?),
            source_lag: Lag::from_raw(id_of(&parts[1], "link source lag")?),
            target: VariableId::from_raw(id_of(&parts[2], "link target")?),
            target_lag: Lag::from_raw(id_of(&parts[3], "link target lag")?),
        });
    }
    Ok(Some(std::sync::Arc::from(out)))
}

fn apply_constraints(
    constraints: &mut DiscoveryConstraints,
    map: &Map<String, Json>,
) -> PyResult<()> {
    if let Some(alpha) = field(map, "alpha") {
        constraints.alpha = alpha
            .as_f64()
            .filter(|alpha| *alpha > 0.0 && *alpha < 1.0)
            .ok_or_else(|| input_err("`alpha` must be a number strictly between 0 and 1"))?;
    }
    if let Some(n) = opt_usize(map, "max_cond_size")? {
        constraints.max_cond_size = n;
    }
    if let Some(n) = opt_u32(map, "min_lag")? {
        constraints.temporal.min_lag = Lag::from_raw(n);
    }
    if let Some(n) = opt_u32(map, "max_lag")? {
        constraints.temporal.max_lag = Lag::from_raw(n);
    }
    if let Some(tag) = field(map, "mask_type").and_then(Json::as_str) {
        constraints.mask_type = CiMaskType::parse(tag).map_err(|e| input_err(e.to_string()))?;
    }
    if let Some(sig) = field(map, "significance") {
        let sig = sig.as_object().ok_or_else(|| input_err("`significance` must be an object"))?;
        constraints.significance = match get_text(sig, "kind")?.as_str() {
            "analytic" => SignificanceMethod::Analytic,
            "block_shuffle" => SignificanceMethod::BlockShuffle {
                replicates: {
                    let replicates = opt_u32(sig, "replicates")?
                        .ok_or_else(|| input_err("block_shuffle needs `replicates`"))?;
                    crate::bridge::check_work("replicates", u64::from(replicates), 8)?;
                    replicates
                },
                block_size: opt_usize(sig, "block_size")?
                    .ok_or_else(|| input_err("block_shuffle needs `block_size`"))?,
            },
            other => return Err(input_err(format!("unknown significance kind {other:?}"))),
        };
    }
    background_knowledge(map)?.apply_to(constraints);
    Ok(())
}

/// Read the background knowledge of a wire object: `required` and `forbidden` links
/// `[source, source_lag, target, target_lag]`, `tiers` (lists of variable positions) and
/// `max_parents`; an absent key states nothing.
///
/// The one parser of background knowledge: the selective contracts and the ordinary discovery
/// entry points both read it here, so the same statement means the same thing on either path.
pub(crate) fn background_knowledge(map: &Map<String, Json>) -> PyResult<BackgroundKnowledge> {
    let tiers: std::sync::Arc<[std::sync::Arc<[VariableId]>]> = match field(map, "tiers") {
        None => std::sync::Arc::from([]),
        Some(tiers) => {
            let tiers = tiers.as_array().ok_or_else(|| input_err("`tiers` must be a list"))?;
            let mut out: Vec<std::sync::Arc<[VariableId]>> = Vec::with_capacity(tiers.len());
            for tier in tiers {
                let members = tier.as_array().ok_or_else(|| input_err("a tier must be a list"))?;
                let ids = members
                    .iter()
                    .map(|m| id_of(m, "tier member").map(VariableId::from_raw))
                    .collect::<PyResult<Vec<_>>>()?;
                out.push(std::sync::Arc::from(ids));
            }
            std::sync::Arc::from(out)
        }
    };
    Ok(BackgroundKnowledge {
        required: links(map.get("required"))?.unwrap_or_else(|| std::sync::Arc::from([])),
        forbidden: links(map.get("forbidden"))?.unwrap_or_else(|| std::sync::Arc::from([])),
        tiers,
        max_parents: opt_usize(map, "max_parents")?,
    })
}

fn fdr_of(
    map: &Map<String, Json>,
    current: Option<FdrAdjustment>,
) -> PyResult<Option<FdrAdjustment>> {
    match map.get("fdr") {
        None => Ok(current),
        Some(Json::Null) => Ok(None),
        Some(Json::Object(obj)) => {
            let method = match get_text(obj, "method")?.as_str() {
                "bh" => MultipleTestingMethod::BenjaminiHochberg,
                "by" => MultipleTestingMethod::BenjaminiYekutieli,
                "bonferroni" => MultipleTestingMethod::Bonferroni,
                "holm" => MultipleTestingMethod::Holm,
                other => return Err(input_err(format!("unknown multiplicity method {other:?}"))),
            };
            let exclude = obj
                .get("exclude_contemporaneous")
                .and_then(Json::as_bool)
                .ok_or_else(|| input_err("fdr needs `exclude_contemporaneous`"))?;
            Ok(Some(FdrAdjustment { method, exclude_contemporaneous: exclude }))
        }
        Some(_) => Err(input_err("`fdr` must be null or an object")),
    }
}

fn populations(map: &Map<String, Json>) -> PyResult<(Option<String>, Vec<String>)> {
    let population = match field(map, "population") {
        None => None,
        Some(v) => Some(
            v.as_str().map(str::to_owned).ok_or_else(|| input_err("`population` must be text"))?,
        ),
    };
    let additional = match field(map, "additional_populations") {
        None => Vec::new(),
        Some(v) => v
            .as_array()
            .ok_or_else(|| input_err("`additional_populations` must be a list"))?
            .iter()
            .map(|p| {
                p.as_str().map(str::to_owned).ok_or_else(|| input_err("a population must be text"))
            })
            .collect::<PyResult<Vec<_>>>()?,
    };
    Ok((population, additional))
}

fn variables_of(n: usize) -> PyResult<Vec<VariableId>> {
    let n = u32::try_from(n).map_err(|_| input_err("too many variables"))?;
    Ok((0..n).map(VariableId::from_raw).collect())
}

pub(crate) fn static_contract(
    map: &Map<String, Json>,
    n: usize,
) -> PyResult<StaticDiscoveryContract> {
    let algorithm = match get_text(map, "algorithm")?.as_str() {
        "pc" => StaticAlgorithm::Pc,
        "fci" => StaticAlgorithm::Fci,
        other => return Err(input_err(format!("unknown static algorithm {other:?}"))),
    };
    let mut contract = StaticDiscoveryContract::new(
        algorithm,
        variables_of(n)?,
        CiTestSpec::named(get_text(map, "ci_test")?),
        get_u64(map, "seed")?,
    );
    apply_constraints(&mut contract.constraints, map)?;
    contract.fdr = fdr_of(map, contract.fdr)?;
    if let Some(nodes) = opt_usize(map, "possible_d_sep_max_nodes")? {
        contract.possible_d_sep_max_nodes = Some(nodes);
    }
    if let Some(budget) = field(map, "discriminating_paths").and_then(Json::as_object) {
        if let Some(n) = opt_usize(budget, "max_paths_per_edge")? {
            contract.discriminating_path_budget.max_paths_per_edge = n;
        }
        if let Some(n) = opt_usize(budget, "max_len")? {
            contract.discriminating_path_budget.max_len = n;
        }
    }
    let (population, additional) = populations(map)?;
    if let Some(p) = population {
        contract.population = p;
    }
    contract.additional_populations = additional;
    Ok(contract)
}

pub(crate) fn temporal_contract(
    map: &Map<String, Json>,
    n: usize,
) -> PyResult<TemporalDiscoveryContract> {
    let algorithm = match get_text(map, "algorithm")?.as_str() {
        "pcmci" => TemporalAlgorithm::Pcmci,
        "pcmci_plus" => TemporalAlgorithm::PcmciPlus,
        other => return Err(input_err(format!("unknown temporal algorithm {other:?}"))),
    };
    let mut contract = TemporalDiscoveryContract::new(
        algorithm,
        variables_of(n)?,
        CiTestSpec::named(get_text(map, "ci_test")?),
        get_u64(map, "seed")?,
    );
    apply_constraints(&mut contract.constraints, map)?;
    contract.fdr = fdr_of(map, contract.fdr)?;
    let (population, additional) = populations(map)?;
    if let Some(p) = population {
        contract.population = p;
    }
    contract.additional_populations = additional;
    Ok(contract)
}

// ---------------------------------------------------------------------------
// Results as JSON.
// ---------------------------------------------------------------------------

pub(crate) fn hex(bytes: &[u8; 32]) -> String {
    antecedent::identity::to_hex(bytes)
}

pub(crate) fn node_json(node: antecedent::discovery::selective::StructureNode) -> Json {
    json!({ "kind": node.kind, "variable": node.variable, "aux": node.aux })
}

fn structure_json(structure: &DiscoveredStructure) -> Json {
    let edges: Vec<Json> = structure
        .edges()
        .iter()
        .map(|e| {
            json!({
                "a": node_json(e.a),
                "b": node_json(e.b),
                "at_a": e.at_a.as_str(),
                "at_b": e.at_b.as_str(),
                "middle": e.middle,
                "unresolved_reason": e.unresolved_reason(),
            })
        })
        .collect();
    json!({
        "class": structure.class().as_str(),
        "nodes": structure.nodes().iter().copied().map(node_json).collect::<Vec<_>>(),
        "edges": edges,
        "identity": hex(&structure.identity()),
        "fully_directed": structure.is_fully_directed(),
    })
}

fn link_json(link: &LaggedLink, statistic: f64, p_value: f64, adjusted: Option<f64>) -> Json {
    json!({
        "source": link.source.raw(),
        "source_lag": link.source_lag.raw(),
        "target": link.target.raw(),
        "target_lag": link.target_lag.raw(),
        "tested": statistic.is_finite() && p_value.is_finite(),
        "statistic": statistic,
        "p_value": p_value,
        "adjusted_p_value": adjusted,
    })
}

fn evidence_json(native: &NativeResult) -> Vec<Json> {
    let scored: Vec<_> = match native {
        NativeResult::StaticCpdag(r) => r.evidence.links.to_vec(),
        NativeResult::StaticPag(r) => r.evidence.links.to_vec(),
        NativeResult::TemporalDag(r) => r.evidence.links.to_vec(),
        NativeResult::TemporalCpdag(r) => r.evidence.links.to_vec(),
        _ => Vec::new(),
    };
    scored.iter().map(|s| link_json(&s.link, s.statistic, s.p_value, s.adjusted_p_value)).collect()
}

/// The discovery report and outcome texts as one JSON value, each parsed or an error.
pub(crate) fn discovery_value(report: &str, outcome: &str) -> PyResult<Json> {
    let parse = |text: &str, what: &str| {
        crate::bridge::from_str_bounded::<Json>(crate::bridge::admit_text(text)?)
            .map_err(|error| crate::serialization_err(format!("discovery {what}: {error}")))
    };
    Ok(serde_json::json!({
        "report": parse(report, "report")?,
        "outcome": parse(outcome, "outcome")?,
    }))
}

pub(crate) fn outcome_json(outcome: &DiscoveryOutcome) -> String {
    let unresolved: Vec<Json> = outcome
        .structure
        .unresolved_edges()
        .iter()
        .map(|u| {
            json!({
                "a": node_json(u.edge.a),
                "b": node_json(u.edge.b),
                "at_a": u.edge.at_a.as_str(),
                "at_b": u.edge.at_b.as_str(),
                "reason": u.reason,
            })
        })
        .collect();
    json!({
        "structure": structure_json(&outcome.structure),
        "unresolved_edges": unresolved,
        "evidence": evidence_json(&outcome.native),
        "diagnostics": outcome.diagnostics,
        "bounded_search_receipts": outcome.bounded_search_receipts,
        "search_incomplete": outcome.search_incomplete,
        "orientation_conflict": outcome.orientation_conflict,
        "structure_identity": hex(&outcome.structure_identity),
        "result_identity": hex(&outcome.result_identity),
    })
    .to_string()
}

pub(crate) fn work_json(work: &WorkUnits) -> Json {
    json!({
        "ci_tests_attempted": work.ci_tests_attempted,
        "ci_tests_completed": work.ci_tests_completed,
        "ci_tests_reused": work.ci_tests_reused,
        "ci_tests_consumed": work.ci_tests_consumed,
        "search_passes": work.search_passes,
        "orientation_runs": work.orientation_runs,
        "orientation_rounds": work.orientation_rounds,
        "orientations_applied": work.orientations_applied,
        "score_evaluations": work.score_evaluations,
        "algorithm_executions": work.algorithm_executions,
    })
}

pub(crate) fn plan_json(plan: &DiscoveryPlan) -> Json {
    let entries: Vec<Json> = plan
        .entries()
        .iter()
        .map(|e| {
            let (status, because): (&str, Vec<&str>) = match &e.decision {
                StageDecision::Reused => ("reused", Vec::new()),
                StageDecision::Recomputed { because } => ("recomputed", because.clone()),
            };
            json!({
                "stage": e.stage.as_str(),
                "status": status,
                "because": because,
                "identity": e.identity.to_hex(),
            })
        })
        .collect();
    json!({ "stages": entries, "pure_reuse": plan.is_pure_reuse() })
}

pub(crate) fn report_value(report: &SelectiveRunReport) -> Json {
    json!({
        "plan": plan_json(&report.plan),
        "work": work_json(&report.work),
        "outcome_changed": report.outcome_changed,
        "retained_statistics": report.retained_statistics,
    })
}

pub(crate) fn report_json(report: &SelectiveRunReport) -> String {
    report_value(report).to_string()
}

fn state_json(state: &PortableDiscoveryState) -> String {
    json!({
        "route": state.route,
        "contract_identity": hex(&state.contract_identity),
        "data_identity": hex(&state.data_identity),
        "rows": state.rows,
        "receipts": state.receipts.len(),
        "receipts_identity": hex(&state.receipts_identity),
        "graph_identity": hex(&state.graph_identity()),
        "result_identity": hex(&state.result_identity),
        "search_incomplete": state.search_incomplete,
        "work": work_json(&state.work),
    })
    .to_string()
}

// ---------------------------------------------------------------------------
// Handle and entry points.
// ---------------------------------------------------------------------------

/// One selective-discovery adapter and the state it retains.
#[pyclass(name = "SelectiveDiscoveryHandle", skip_from_py_object)]
pub(crate) struct SelectiveDiscoveryHandle {
    inner: Option<SelectiveDiscoverySession>,
    kind: &'static str,
}

impl SelectiveDiscoveryHandle {
    pub(crate) fn snapshot_structure(&self) -> PyResult<DiscoveredStructure> {
        self.inner
            .as_ref()
            .and_then(SelectiveDiscoverySession::outcome)
            .map(|outcome| outcome.structure.clone())
            .ok_or_else(|| input_err("stability frequencies require a completed search"))
    }
}

fn kind_of(kind: &str) -> PyResult<&'static str> {
    match kind {
        "static" => Ok("static"),
        "temporal" => Ok("temporal"),
        other => Err(input_err(format!("kind must be `static` or `temporal`, got {other:?}"))),
    }
}

pub(crate) fn contract_map<'a>(parsed: &'a Json, kind: &str) -> PyResult<&'a Map<String, Json>> {
    let map = parsed.as_object().ok_or_else(|| input_err("a contract is a JSON object"))?;
    if get_text(map, "kind")? != kind {
        return Err(input_err(format!("the contract is not a {kind} contract")));
    }
    Ok(map)
}

pub(crate) fn parse_json(text: &str) -> PyResult<Json> {
    crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?)
        .map_err(|e| input_err(format!("contract is not valid JSON: {e}")))
}

/// What a run or plan returns inside the detached closure.
type Ran = (SelectiveDiscoverySession, Result<String, CausalError>);

#[pyclass(skip_from_py_object)]
struct PreparedSelectiveSearch {
    program: antecedent::analysis::selective_discovery::PreparedSelectiveSearch,
    seed: u64,
}

#[pymethods]
impl SelectiveDiscoveryHandle {
    #[new]
    fn new(kind: &str) -> PyResult<Self> {
        let kind = kind_of(kind)?;
        let inner = match kind {
            "static" => SelectiveDiscoverySession::static_search(),
            _ => SelectiveDiscoverySession::temporal_search(),
        };
        Ok(Self { inner: Some(inner), kind })
    }

    #[pyo3(signature = (contract_json, names, columns, *, threads=None, cancel=None))]
    fn prepare(
        &self,
        py: Python<'_>,
        contract_json: &str,
        names: Vec<String>,
        columns: Vec<NumericColumn<'_>>,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<(Option<PreparedSelectiveSearch>, Option<String>)> {
        let parsed = parse_json(contract_json)?;
        let map = contract_map(&parsed, self.kind)?;
        let seed = get_u64(map, "seed")?;
        let batch = crate::numeric_columns_to_batch(&names, &columns)?;
        let ctx =
            crate::py_execution_context_cancel(seed, crate::resolve_user_threads(threads), cancel);
        let session = self.inner.as_ref().ok_or_else(|| input_err("handle is unavailable"))?;
        let result = if self.kind == "static" {
            let contract = static_contract(map, names.len())?;
            crate::detach_catch(py, move || {
                let (data, _): (TabularData, _) = crate::discovery_api::tabular_from_batch(&batch)?;
                Ok(session.prepare_static(&contract, data, &ctx))
            })?
        } else {
            let contract = temporal_contract(map, names.len())?;
            crate::detach_catch(py, move || {
                let (data, _): (TimeSeriesData, _) =
                    crate::discovery_api::series_from_batch(&batch)?;
                Ok(session.prepare_temporal(&contract, data, &ctx))
            })?
        };
        match result {
            Ok(program) => Ok((Some(PreparedSelectiveSearch { program, seed }), None)),
            Err(error) => match causal_refusal_json(&error) {
                Some(refusal) => Ok((None, Some(refusal))),
                None => Err(causal_failure(error)),
            },
        }
    }

    #[pyo3(signature = (plan, *, threads=None, cancel=None))]
    fn run_prepared(
        &mut self,
        py: Python<'_>,
        plan: &mut PreparedSelectiveSearch,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> Reply {
        let ctx = crate::py_execution_context_cancel(
            plan.seed,
            crate::resolve_user_threads(threads),
            cancel,
        );
        let session = self.inner.as_mut().ok_or_else(|| input_err("handle is unavailable"))?;
        let result = crate::detach_catch(py, move || {
            Ok(plan.program.run(session, &ctx).map(|r| report_json(&r)))
        })?;
        causal_reply(result)
    }

    /// Discover, reusing retained statistics where the plan allows. Returns the run report
    /// JSON or a refusal.
    #[pyo3(signature = (contract_json, names, columns, *, threads=None, cancel=None))]
    fn run(
        &mut self,
        py: Python<'_>,
        contract_json: &str,
        names: Vec<String>,
        columns: Vec<NumericColumn<'_>>,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> Reply {
        self.drive(py, contract_json, &names, &columns, threads, cancel, false)
    }

    /// What `run` would reuse, without executing.
    #[pyo3(signature = (contract_json, names, columns, *, threads=None, cancel=None))]
    fn plan(
        &mut self,
        py: Python<'_>,
        contract_json: &str,
        names: Vec<String>,
        columns: Vec<NumericColumn<'_>>,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> Reply {
        self.drive(py, contract_json, &names, &columns, threads, cancel, true)
    }

    /// The retained outcome as JSON, or `None` before any run.
    fn outcome_json(&self) -> Option<String> {
        self.inner.as_ref().and_then(SelectiveDiscoverySession::outcome).map(outcome_json)
    }

    /// Statistics currently retained.
    fn retained_statistics(&self) -> usize {
        self.inner.as_ref().map_or(0, SelectiveDiscoverySession::retained_statistics)
    }

    /// Add this run's data, statistics and structure (and a declared completion) to a
    /// composition graph. Returns `{"graph", "keys"}` JSON, or a refusal of the graph.
    #[pyo3(signature = (graph_json, prefix, completion_label=None, completion_identity=None))]
    fn add_claims(
        &self,
        graph_json: Option<&str>,
        prefix: &str,
        completion_label: Option<&str>,
        completion_identity: Option<&str>,
    ) -> Reply {
        let adapter = self.inner.as_ref();
        let (Some(inputs), Some(data), Some(outcome)) = (
            adapter.and_then(SelectiveDiscoverySession::inputs),
            adapter.and_then(SelectiveDiscoverySession::data_identity),
            adapter.and_then(SelectiveDiscoverySession::outcome),
        ) else {
            return Err(input_err("run discovery before adding its claims to a graph"));
        };
        let completion = declared_completion(completion_label, completion_identity)?;
        let Some(mut graph) = claim_graph(graph_json)? else {
            return Ok((None, Some(claim_graph_refusal(graph_json)?)));
        };
        let snapshot = DiscoverySnapshot { inputs, data, outcome, completion: completion.as_ref() };
        match add_discovery_claims(&mut graph, prefix, &snapshot) {
            Ok(keys) => Ok((Some(claims_json(&graph, &[(None, keys)])), None)),
            Err(error) => {
                Ok((None, Some(crate::composition_verification_api::graph_refusal(&error))))
            }
        }
    }

    /// The `Stage::Graph` identity of the retained structure accepted by `declared_by`
    /// (with the declared completion, when given), or the refusal of an unresolved or
    /// bound-exhausted structure.
    #[pyo3(signature = (declared_by, completion_label=None, completion_identity=None))]
    fn accepted_graph_stage_identity(
        &self,
        declared_by: &str,
        completion_label: Option<&str>,
        completion_identity: Option<&str>,
    ) -> Reply {
        let Some(outcome) = self.inner.as_ref().and_then(SelectiveDiscoverySession::outcome) else {
            return Err(input_err("run discovery before accepting its graph"));
        };
        let completion = declared_completion(completion_label, completion_identity)?;
        let acceptance = GraphAcceptance { declared_by: declared_by.to_owned(), completion };
        match accepted_graph_stage_identity(outcome, &acceptance) {
            Ok(identity) => Ok((Some(identity.to_hex()), None)),
            Err(refusal) => Ok((None, Some(structure_refusal(&refusal)))),
        }
    }

    /// The portable state summary and the artifact bytes with identity, or a refusal.
    #[allow(clippy::type_complexity, reason = "native triple of summary, bytes and identity")]
    fn export(
        &self,
        py: Python<'_>,
        artifact_id: &str,
    ) -> PyResult<(Option<(String, Py<PyBytes>, String)>, Option<String>)> {
        let Some(session) = self.inner.as_ref() else {
            return Ok((None, None));
        };
        let state = match session.export_state() {
            Ok(state) => state,
            Err(error) => {
                return match causal_refusal_json(&error) {
                    Some(refusal) => Ok((None, Some(refusal))),
                    None => Err(causal_failure(error)),
                };
            }
        };
        if artifact_id.trim().is_empty() {
            return Err(input_err("artifact_id must be non-empty"));
        }
        match SelectiveDiscoveryArtifact::seal(&state) {
            Ok((artifact, _)) => match SelectiveDiscoveryArtifact::to_bytes(&state, artifact_id) {
                Ok(bytes) => {
                    // The state states no producer identity beyond its own, which a consumer
                    // retains separately.
                    let container = crate::bridge::family_output(
                        ARTIFACT_KIND,
                        &serde_json::Value::Null,
                        &bytes,
                    )?;
                    Ok((
                        Some((
                            state_json(&state),
                            PyBytes::new(py, &container).unbind(),
                            artifact.identity().to_owned(),
                        )),
                        None,
                    ))
                }
                Err(error) => Ok((None, Some(artifact_refusal(&error)))),
            },
            Err(error) => Ok((None, Some(artifact_refusal(&error)))),
        }
    }

    /// Refusal of a recovery or error-control claim for the retained structure.
    fn request_recovery_claim(&self) -> String {
        self.unsupported_claim(|o| request_recovery_claim(o).map(|_| ()))
    }

    /// Refusal of an interval for a downstream estimate resting on the retained structure.
    fn request_downstream_interval(&self) -> String {
        self.unsupported_claim(|o| request_downstream_interval(o).map(|_| ()))
    }

    /// The structural transport verdict of a mean-curve query across the retained class.
    ///
    /// Returns `(envelope_json, refusal_json)`; a PAG, a temporal structure, an exhausted
    /// search bound, an orientation conflict and a target outside the structure are refusals.
    #[pyo3(signature = (query_json, selection_targets, member_bound=None, *, threads=None, cancel=None))]
    fn transport_across_class(
        &self,
        py: Python<'_>,
        query_json: &str,
        selection_targets: Vec<u32>,
        member_bound: Option<usize>,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<(Option<String>, Option<String>)> {
        let Some(outcome) = self.inner.as_ref().and_then(SelectiveDiscoverySession::outcome) else {
            return Ok((
                None,
                Some(refusal_json(
                    antecedent::reason::reason_code!("invalid_argument"),
                    STAGE,
                    antecedent::reason::reason_details::selective_discovery::NOTHING_RETAINED,
                    "no discovery has run",
                    "run discovery before requesting transport across its class",
                )),
            ));
        };
        crate::discovered_transport_api::across_outcome(
            py,
            outcome,
            query_json,
            &selection_targets,
            member_bound,
            threads,
            cancel,
        )
    }

    /// The structural transport verdict of a mean-curve query at a declared horizon across the
    /// retained temporal class.
    ///
    /// Returns `(envelope_json, refusal_json)`.
    #[pyo3(signature = (query_json, selection_targets, horizon_steps, history=None, member_bound=None, *, threads=None, cancel=None))]
    fn transport_across_temporal_class(
        &self,
        py: Python<'_>,
        query_json: &str,
        selection_targets: Vec<u32>,
        horizon_steps: u32,
        history: Option<u32>,
        member_bound: Option<usize>,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<(Option<String>, Option<String>)> {
        crate::bridge::check_work("horizon_steps", u64::from(horizon_steps), 8)?;
        let Some(outcome) = self.inner.as_ref().and_then(SelectiveDiscoverySession::outcome) else {
            return Ok((
                None,
                Some(refusal_json(
                    antecedent::reason::reason_code!("invalid_argument"),
                    STAGE,
                    antecedent::reason::reason_details::selective_discovery::NOTHING_RETAINED,
                    "no discovery has run",
                    "run discovery before requesting transport across its class",
                )),
            ));
        };
        crate::discovered_transport_api::across_temporal_outcome(
            py,
            outcome,
            horizon_steps,
            history,
            query_json,
            &selection_targets,
            member_bound,
            threads,
            cancel,
        )
    }

    /// Refusal of a selection diagram built from the retained structure.
    fn request_selection_diagram(&self, targets: Vec<u32>) -> String {
        let Some(outcome) = self.inner.as_ref().and_then(SelectiveDiscoverySession::outcome) else {
            return refusal_json(
                antecedent::reason::reason_code!("invalid_argument"),
                STAGE,
                antecedent::reason::reason_details::selective_discovery::NOTHING_RETAINED,
                "no discovery has run",
                "run discovery before requesting a selection diagram",
            );
        };
        let ids: Vec<VariableId> = targets.into_iter().map(VariableId::from_raw).collect();
        match request_selection_diagram(outcome, &ids) {
            Err(refusal) => structure_refusal(&refusal),
            Ok(never) => match never {},
        }
    }
}

impl SelectiveDiscoveryHandle {
    fn unsupported_claim(
        &self,
        request: impl FnOnce(&DiscoveryOutcome) -> Result<(), SelectiveDiscoveryError>,
    ) -> String {
        let Some(outcome) = self.inner.as_ref().and_then(SelectiveDiscoverySession::outcome) else {
            return refusal_json(
                antecedent::reason::reason_code!("invalid_argument"),
                STAGE,
                antecedent::reason::reason_details::selective_discovery::NOTHING_RETAINED,
                "no discovery has run",
                "run discovery before making a claim request",
            );
        };
        match request(outcome) {
            Err(error) => error_json(&error).unwrap_or_default(),
            Ok(()) => String::new(),
        }
    }

    #[allow(clippy::too_many_arguments, reason = "mirrors the pyfunction signature")]
    fn drive(
        &mut self,
        py: Python<'_>,
        contract_json: &str,
        names: &[String],
        columns: &[NumericColumn<'_>],
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
        plan_only: bool,
    ) -> Reply {
        let parsed = parse_json(contract_json)?;
        let map = contract_map(&parsed, self.kind)?;
        let seed = get_u64(map, "seed")?;
        // Funding the input copies observes the token first; a cancelled run is the discovery
        // algorithm's cancellation, as when the token fires during the run.
        let batch = crate::numeric_columns_to_batch(names, columns).map_err(|error| {
            if error.is_instance_of::<crate::CausalCancelledError>(py) {
                crate::CausalDiscoveryError::new_err(error.value(py).to_string())
            } else {
                error
            }
        })?;
        let ctx =
            crate::py_execution_context_cancel(seed, crate::resolve_user_threads(threads), cancel);
        let mut session = self.inner.take().ok_or_else(|| input_err("handle is unavailable"))?;
        let n = names.len();
        let outcome: PyResult<Ran> = if self.kind == "static" {
            let contract = match static_contract(map, n) {
                Ok(c) => c,
                Err(e) => {
                    self.inner = Some(session);
                    return Err(e);
                }
            };
            crate::detach_catch(py, move || {
                let (data, _): (TabularData, _) = crate::discovery_api::tabular_from_batch(&batch)?;
                let result = if plan_only {
                    session.plan_static(&contract, &data, &ctx).map(|p| plan_json(&p).to_string())
                } else {
                    session.run_static(&contract, data, &ctx).map(|r| report_json(&r))
                };
                Ok((session, result))
            })
        } else {
            let contract = match temporal_contract(map, n) {
                Ok(c) => c,
                Err(e) => {
                    self.inner = Some(session);
                    return Err(e);
                }
            };
            crate::detach_catch(py, move || {
                let (data, _): (TimeSeriesData, _) =
                    crate::discovery_api::series_from_batch(&batch)?;
                let result = if plan_only {
                    session.plan_temporal(&contract, &data, &ctx).map(|p| plan_json(&p).to_string())
                } else {
                    session.run_temporal(&contract, data, &ctx).map(|r| report_json(&r))
                };
                Ok((session, result))
            })
        };
        match outcome {
            Ok((session, result)) => {
                self.inner = Some(session);
                causal_reply(result)
            }
            Err(error) => {
                // The detached call failed before returning the session (an input or
                // conversion failure inside the closure): start from no retained state.
                self.inner = Some(match self.kind {
                    "static" => SelectiveDiscoverySession::static_search(),
                    _ => SelectiveDiscoverySession::temporal_search(),
                });
                Err(error)
            }
        }
    }
}

fn scope_ids(value: Option<&Json>, what: &str) -> PyResult<Vec<VariableId>> {
    value
        .and_then(Json::as_array)
        .ok_or_else(|| input_err(format!("{what} must be a list of variable positions")))?
        .iter()
        .map(|item| id_of(item, what).map(VariableId::from_raw))
        .collect()
}

fn scope_statement(item: &Json) -> PyResult<FixedStatement> {
    let map = item.as_object().ok_or_else(|| input_err("a fixed pair must be an object"))?;
    let (a, b) = (
        id_of(map.get("a").unwrap_or(&Json::Null), "a")?,
        id_of(map.get("b").unwrap_or(&Json::Null), "b")?,
    );
    let kind = match get_text(map, "kind")?.as_str() {
        "present" => FixedKind::Present,
        "absent" => FixedKind::Absent {
            separating_set: match map.get("separating_set") {
                None | Some(Json::Null) => None,
                other => Some(scope_ids(other, "separating_set")?),
            },
        },
        other => return Err(input_err(format!("unknown fixed kind {other:?}"))),
    };
    let justification = match (
        map.get("source").and_then(Json::as_str),
        map.get("assumption").and_then(Json::as_str),
    ) {
        (Some(hex), None) => ScopeJustification::LedgerSource(
            *SourceId::from_hex(hex)
                .ok_or_else(|| input_err(format!("`{hex}` is not an evidence source identity")))?
                .digest()
                .as_bytes(),
        ),
        (None, Some(text)) => ScopeJustification::Assumption(text.to_owned()),
        _ => return Err(input_err("a fixed pair needs exactly one of a source or an assumption")),
    };
    Ok(FixedStatement {
        a: VariableId::from_raw(a),
        b: VariableId::from_raw(b),
        kind,
        justification,
    })
}

/// Discover under a scope: the pairs the scope fixes are never tested. A fixed statement
/// justified by a ledger source is checked against `data_sources` in `ledger`. Returns
/// `{"report", "outcome"}` JSON or a refusal.
#[pyfunction]
#[pyo3(signature = (contract_json, scope_json, names, columns, data_sources, ledger=None, *, threads=None, cancel=None))]
#[allow(clippy::too_many_arguments, reason = "mirrors the Python entry")]
fn selective_discovery_scoped(
    py: Python<'_>,
    contract_json: &str,
    scope_json: &str,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    data_sources: Vec<String>,
    ledger: Option<PyRef<'_, EvidenceLedgerHandle>>,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
) -> Reply {
    let parsed = parse_json(contract_json)?;
    let map = contract_map(&parsed, "static")?;
    let seed = get_u64(map, "seed")?;
    let contract = static_contract(map, names.len())?;
    let scope_value = parse_json(scope_json)?;
    let scope_map =
        scope_value.as_object().ok_or_else(|| input_err("a scope must be an object"))?;
    let affected = scope_ids(scope_map.get("affected"), "affected")?;
    let fixed = scope_map
        .get("fixed")
        .and_then(Json::as_array)
        .ok_or_else(|| input_err("fixed must be a list"))?
        .iter()
        .map(scope_statement)
        .collect::<PyResult<Vec<_>>>()?;
    let sources = data_sources
        .iter()
        .map(|hex| {
            SourceId::from_hex(hex)
                .ok_or_else(|| input_err(format!("`{hex}` is not an evidence source identity")))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let scope = match ScopeReceipt::new(&contract.variables, affected, fixed) {
        Ok(scope) => scope,
        Err(error) => return reply(Err(error)),
    };
    if scope.ledger_sources().is_empty() {
        // Nothing to decide against a ledger.
    } else if let Some(ledger) = &ledger {
        if let Err(error) = check_scope_independence(&scope, &sources, ledger.session()) {
            return reply(Err(error));
        }
    } else {
        return Err(input_err(
            "a fixed pair justified by a ledger source needs the evidence ledger",
        ));
    }
    let batch = crate::numeric_columns_to_batch(&names, &columns)?;
    let ctx =
        crate::py_execution_context_cancel(seed, crate::resolve_user_threads(threads), cancel);
    let scoped = ScopedDiscoveryContract { contract, scope };
    let result = crate::detach_catch(py, move || {
        let (data, _): (TabularData, _) = crate::discovery_api::tabular_from_batch(&batch)?;
        Ok(scoped_static_search(&scoped, &data, &ctx))
    })?;
    match result {
        Ok(result) => {
            let report = serde_json::from_str::<Json>(&report_json(&result.report))
                .map_err(|e| input_err(e.to_string()))?;
            let outcome = serde_json::from_str::<Json>(&outcome_json(&result.outcome))
                .map_err(|e| input_err(e.to_string()))?;
            Ok((Some(json!({"report": report, "outcome": outcome}).to_string()), None))
        }
        Err(error) => Err(crate::py_err(error)),
    }
}

type Resumed = (Option<SelectiveDiscoveryHandle>, Option<String>, Option<String>);

/// Resume from artifact bytes: the algorithm is replayed over the receipts only.
///
/// `columns` is `None` when the consumer has no raw data, which is refused.
#[pyfunction]
#[pyo3(signature = (kind, contract_json, names, columns, artifact, expected_identity=None, *, threads=None, cancel=None))]
#[allow(clippy::too_many_arguments, reason = "one resume request")]
fn selective_discovery_resume(
    py: Python<'_>,
    kind: &str,
    contract_json: &str,
    names: Vec<String>,
    columns: Option<Vec<NumericColumn<'_>>>,
    artifact: &[u8],
    expected_identity: Option<&str>,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Resumed> {
    let kind = kind_of(kind)?;
    let parsed = parse_json(contract_json)?;
    let map = contract_map(&parsed, kind)?;
    let seed = get_u64(map, "seed")?;
    let artifact = match family_artifact(artifact) {
        Ok(artifact) => artifact,
        Err(refusal) => return Ok((None, None, Some(refusal))),
    };
    let state = match SelectiveDiscoveryArtifact::from_bytes(&artifact, expected_identity) {
        Ok(a) => a.state().clone(),
        Err(error) => return Ok((None, None, Some(artifact_refusal(&error)))),
    };
    let batch = match columns {
        Some(columns) => Some(crate::numeric_columns_to_batch(&names, &columns)?),
        None => None,
    };
    let ctx =
        crate::py_execution_context_cancel(seed, crate::resolve_user_threads(threads), cancel);
    let n = names.len();
    let result: Result<(SelectiveDiscoverySession, SelectiveRunReport), CausalError> =
        if kind == "static" {
            let contract = static_contract(map, n)?;
            crate::detach_catch(py, move || {
                let data = match &batch {
                    Some(b) => Some(crate::discovery_api::tabular_from_batch(b)?.0),
                    None => None,
                };
                Ok(SelectiveDiscoverySession::resume_static(&contract, data, &state, &ctx))
            })?
        } else {
            let contract = temporal_contract(map, n)?;
            crate::detach_catch(py, move || {
                let data = match &batch {
                    Some(b) => Some(crate::discovery_api::series_from_batch(b)?.0),
                    None => None,
                };
                Ok(SelectiveDiscoverySession::resume_temporal(&contract, data, &state, &ctx))
            })?
        };
    match result {
        Ok((session, report)) => Ok((
            Some(SelectiveDiscoveryHandle { inner: Some(session), kind }),
            Some(report_json(&report)),
            None,
        )),
        Err(error) => match causal_refusal_json(&error) {
            Some(refusal) => Ok((None, None, Some(refusal))),
            None => Err(causal_failure(error)),
        },
    }
}

/// The stored metadata of an artifact, readable without raw data; nothing is replayed.
#[pyfunction]
fn selective_discovery_inspect(artifact: &[u8]) -> (Option<String>, Option<String>) {
    let artifact = match family_artifact(artifact) {
        Ok(artifact) => artifact,
        Err(refusal) => return (None, Some(refusal)),
    };
    match SelectiveDiscoveryArtifact::inspect(&artifact) {
        Ok(meta) => match serde_json::to_string(&meta) {
            Ok(text) => (Some(text), None),
            Err(error) => (
                None,
                Some(refusal_json(
                    antecedent::reason::reason_code!("invalid_argument"),
                    STAGE,
                    antecedent::reason::reason_details::selective_discovery::ARTIFACT_INVALID,
                    &error.to_string(),
                    "supply an intact selective_discovery_v1 artifact",
                )),
            ),
        },
        Err(error) => (None, Some(artifact_refusal(&error))),
    }
}

/// Validate an artifact and return its identity, checking an independently retained identity.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity=None))]
fn selective_discovery_consume(
    artifact: &[u8],
    expected_identity: Option<&str>,
) -> (Option<String>, Option<String>) {
    let artifact = match family_artifact(artifact) {
        Ok(artifact) => artifact,
        Err(refusal) => return (None, Some(refusal)),
    };
    match SelectiveDiscoveryArtifact::from_bytes(&artifact, expected_identity) {
        Ok(a) => (
            Some(
                json!({ "identity": a.identity(), "state": serde_json::from_str::<Json>(&state_json(a.state())).unwrap_or(Json::Null) })
                    .to_string(),
            ),
            None,
        ),
        Err(error) => (None, Some(artifact_refusal(&error))),
    }
}

/// The refusal of score-based search reuse.
#[pyfunction]
fn selective_discovery_score_search_refusal() -> String {
    match request_score_search_reuse() {
        Err(error) => error_json(&error).unwrap_or_default(),
        Ok(never) => match never {},
    }
}

// ---------------------------------------------------------------------------
// Per-population discovery.
// ---------------------------------------------------------------------------

fn declared_completion(
    label: Option<&str>,
    identity: Option<&str>,
) -> PyResult<Option<DeclaredCompletion>> {
    match (label, identity) {
        (None, None) => Ok(None),
        (Some(label), Some(identity)) => {
            let digest = parse_digest_hex(identity)
                .ok_or_else(|| input_err("a completion identity is 64 hexadecimal characters"))?;
            Ok(Some(DeclaredCompletion { label: label.to_owned(), identity: *digest.as_bytes() }))
        }
        _ => Err(input_err("a declared completion needs both a label and an identity")),
    }
}

/// The graph to add to: empty when none is given, `None` when the declaration does not
/// validate (the refusal is rendered by [`claim_graph_refusal`]).
fn claim_graph(graph_json: Option<&str>) -> PyResult<Option<CompositionGraph>> {
    Ok(parsed_graph(graph_json)?.ok())
}

fn parsed_graph(graph_json: Option<&str>) -> PyResult<Result<CompositionGraph, GraphError>> {
    match graph_json {
        None => Ok(Ok(CompositionGraph::new())),
        Some(text) => {
            let value: Json = crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?)
                .map_err(|e| input_err(format!("graph is not valid JSON: {e}")))?;
            crate::composition_verification_api::parse_graph(&value, "graph")
        }
    }
}

fn claim_graph_refusal(graph_json: Option<&str>) -> PyResult<String> {
    match parsed_graph(graph_json)? {
        Err(error) => Ok(crate::composition_verification_api::graph_refusal(&error)),
        Ok(_) => Err(input_err("the graph validated")),
    }
}

fn claims_json(graph: &CompositionGraph, keys: &[(Option<String>, DiscoveryClaimKeys)]) -> String {
    let wire = |k: &DiscoveryClaimKeys| {
        json!({
            "data": k.data,
            "statistics": k.statistics,
            "graph": k.graph,
            "completion": k.completion,
            "downstream_anchor": k.downstream_anchor(),
        })
    };
    let keys = match keys {
        [(None, only)] => wire(only),
        many => Json::Object(
            many.iter().map(|(label, k)| (label.clone().unwrap_or_default(), wire(k))).collect(),
        ),
    };
    json!({
        "graph": crate::composition_verification_api::graph_wire(graph),
        "keys": keys,
    })
    .to_string()
}

fn declaration_text(declaration: &SourceDeclaration) -> String {
    declaration_json(declaration).to_string()
}

/// Declare a contiguous row range of a dataset as an evidence source (JSON declaration).
#[pyfunction]
fn selective_discovery_data_source(
    label: &str,
    snapshot_id: &[u8],
    start: u64,
    stop: u64,
) -> PyResult<String> {
    if stop < start {
        return Err(input_err("a row range ends at or after its start"));
    }
    Ok(declaration_text(&discovery_data_source(label, snapshot_id, start..stop)))
}

/// Declare an explicit set of rows as an evidence source (JSON declaration).
#[pyfunction]
fn selective_discovery_rows_source(label: &str, snapshot_id: &[u8], rows: Vec<usize>) -> String {
    declaration_text(&discovery_rows_source(label, snapshot_id, &rows))
}

/// Declare a discovered graph as a fitted-model source derived from used data sources.
#[pyfunction]
fn selective_discovery_graph_source(label: &str, data_sources: Vec<String>) -> PyResult<String> {
    let ids = data_sources
        .iter()
        .map(|id| {
            SourceId::from_hex(id)
                .ok_or_else(|| input_err("a source id is 64 hexadecimal characters"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(declaration_text(&discovered_graph_source(label, ids)))
}

/// Whether the search settled an edge whose middle state is `middle`.
#[pyfunction]
fn selective_edge_middle_settled(middle: u8) -> bool {
    antecedent::discovery::selective::StructureEdge::middle_is_settled(middle)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(selective_edge_middle_settled, module)?)?;
    module.add_function(wrap_pyfunction!(selective_discovery_data_source, module)?)?;
    module.add_function(wrap_pyfunction!(selective_discovery_rows_source, module)?)?;
    module.add_function(wrap_pyfunction!(selective_discovery_graph_source, module)?)?;
    module.add_class::<PreparedSelectiveSearch>()?;
    module.add_class::<SelectiveDiscoveryHandle>()?;
    module.add_function(wrap_pyfunction!(selective_discovery_scoped, module)?)?;
    module.add_function(wrap_pyfunction!(selective_discovery_resume, module)?)?;
    module.add_function(wrap_pyfunction!(selective_discovery_inspect, module)?)?;
    module.add_function(wrap_pyfunction!(selective_discovery_consume, module)?)?;
    module.add_function(wrap_pyfunction!(selective_discovery_score_search_refusal, module)?)?;
    compiled::register(module)?;
    per_population::register(module)?;
    sample_split::register(module)?;
    Ok(())
}

#[cfg(test)]
mod selective_link_json_tests {
    use super::{Lag, LaggedLink, VariableId, link_json};

    #[test]
    fn untested_nan_statistics_are_explicitly_marked() {
        let link = LaggedLink {
            source: VariableId::from_raw(0),
            source_lag: Lag::CONTEMPORANEOUS,
            target: VariableId::from_raw(1),
            target_lag: Lag::CONTEMPORANEOUS,
        };
        let absent = link_json(&link, f64::NAN, f64::NAN, None);
        assert_eq!(absent["tested"], false);
        assert!(absent["statistic"].is_null());
        assert!(absent["p_value"].is_null());
        let tested = link_json(&link, 1.0, 0.25, Some(0.5));
        assert_eq!(tested["tested"], true);
        assert_eq!(tested["p_value"], 0.25);
    }
}

#[cfg(test)]
mod compact_refusal_tests {
    use super::refusal_json;

    #[test]
    fn selective_discovery_refusal_preserves_six_field_json() {
        for remedy in ["", "retry \"quoted\""] {
            let expected = serde_json::json!({"code":"code", "stage":"stage", "detail":"detail", "message":"line\nbreak", "offending":null, "remedy":remedy}).to_string();
            assert_eq!(refusal_json("code", "stage", "detail", "line\nbreak", remedy), expected);
        }
    }
}
