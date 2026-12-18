//! Python bindings for candidate generation and evidence plans.
//!
//! Python declares the failed identification (a graph, a treatment, an outcome, the
//! variables measured today and, optionally, a sensitivity finding) and the studies
//! that might close the gap, all spelled in variable names. The theorem routes, the
//! obligations, the unfinished study templates, each route's theorem check, the
//! value evaluation, the ordering and the `evidence_plan_v1` artifact are Rust's. A
//! refusal comes back as the registered `CausalUnsupportedError` with its reason
//! code and stable detail in the message.
use crate::graphs::{Admg, Dag};
use crate::repair_api::{obligation_json, parse_candidates};
use crate::transport_common::{
    execution_context, frame_named_artifact, resolve, unframe_named_artifact_within,
};
use antecedent::analysis::design_planning_programs::{
    TerminalError, compile_graph_identification, compile_structure_identification,
};
use antecedent::analysis::evidence_plan::{
    EvidencePlanFacadeError, EvidencePlanRequest, EvidenceValueRequest, PreparedEvidencePlan,
    plan_over_routes, prepare_over_routes, variable_names,
};
use antecedent::analysis::fallback::{failure_capability_parts, failure_next_actions};
use antecedent::analysis::input_decision_programs::{
    CompiledEvidenceObligations, compile_evidence_obligations,
};
use antecedent::analysis::repair::{
    RepairConsumeLimits, RepairLimits, RepairObjective, SensitivityFinding, SensitivityMethod,
};
use antecedent::design::structure_identification::GraphIdentFlag;
use antecedent::design::{
    CandidateGeneration, CandidateTemplate, EvidencePlan, EvidencePlanArtifact,
    EvidencePlanArtifactError, FailureRoutes, GraphPosteriorSample, PlanOption,
    StructureIdentificationError, failure_routes, generate_candidates,
};
use antecedent::execution::SearchLimits;
use antecedent::graph::Admg as CoreAdmg;
use antecedent::identify::{
    DerivationTrace, IdentificationPerformanceRecord, IdentificationResult,
};
use antecedent::prelude::VariableId;
use antecedent::query::{AverageEffectQuery, CausalQuery};
use antecedent::schema::AssumptionSet;
use pyo3::prelude::*;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::sync::Arc;

/// Magic prefix of a portable evidence plan: the design crate's container bytes,
/// framed with the variable names the plan was declared under.
pub(crate) const EVIDENCE_PLAN_PREFIX: &[u8] = b"ANTECEDENT-EVIDENCE-PLAN\x01";

fn facade_error(error: &EvidencePlanFacadeError) -> PyErr {
    // Every variant but the value evaluation's renders its own detail first.
    let text = match error {
        EvidencePlanFacadeError::Value(_) => format!("{}: {error}", error.detail()),
        _ => error.to_string(),
    };
    crate::refusal(error.code(), text)
}

fn artifact_error(error: &EvidencePlanArtifactError) -> PyErr {
    crate::refusal(error.code, format!("{}: {}", error.detail, error.message))
}

fn names_of(names: &[String], variables: &[VariableId]) -> Vec<String> {
    variables
        .iter()
        .map(|v| names.get(v.as_usize()).cloned().unwrap_or_else(|| format!("v{}", v.raw())))
        .collect()
}

fn ids_of(ids: &[Arc<str>]) -> Vec<String> {
    ids.iter().map(ToString::to_string).collect()
}

fn template_json(template: &CandidateTemplate, names: &[String]) -> Value {
    let mut label = format!("{} in {}", template.kind.as_str(), template.population);
    if !template.interventions.is_empty() {
        let _ = write!(label, " setting [{}]", names_of(names, &template.interventions).join(", "));
    }
    if !template.measured.is_empty() {
        let _ = write!(label, " measuring [{}]", names_of(names, &template.measured).join(", "));
    }
    json!({
        "label": label,
        "kind": template.kind.as_str(),
        "population": template.population.as_ref(),
        "interventions": names_of(names, &template.interventions),
        "measured": names_of(names, &template.measured),
        "joint": template.joint_measurement,
        "evidence": template.expected_evidence.iter().map(|e| json!({
            "population": e.population.as_ref(),
            "interventions": names_of(names, &e.interventions),
            "levels": {},
            "conditioned_on": names_of(names, &e.conditioned_on),
            "measured": names_of(names, &e.measured),
            "joint": matches!(e.distribution, antecedent::query::DistributionAvailability::Joint),
        })).collect::<Vec<_>>(),
        "addresses": ids_of(&template.addresses),
        "routes": ids_of(&template.routes),
        "minimum_sample_size": template.minimum_sample_size,
    })
}

pub(crate) fn generation_json(generation: &CandidateGeneration, names: &[String]) -> Value {
    json!({
        "templates": generation.templates.iter().map(|t| template_json(t, names)).collect::<Vec<_>>(),
        "unmatched": generation.unmatched.iter().map(|u| json!({
            "id": u.id.as_ref(),
            "kind": u.kind.as_str(),
            "route": u.route.as_ref(),
            "reason": u.reason,
        })).collect::<Vec<_>>(),
    })
}

fn option_json(option: &PlanOption) -> Value {
    json!({
        "rank": option.rank,
        "route": option.route,
        "members": option.members.iter().map(AsRef::as_ref).collect::<Vec<&str>>(),
        "labels": option.labels.iter().map(AsRef::as_ref).collect::<Vec<&str>>(),
        "gate": option.gate.as_str(),
        "reasons": option.reasons,
        "derivation": option.derivation.as_ref().map(|d| json!({
            "checker": d.checker, "steps": d.steps, "verified": d.verified,
        })),
        "resolves": option.resolves.iter().map(AsRef::as_ref).collect::<Vec<&str>>(),
        "unresolved": option.unresolved.iter().map(AsRef::as_ref).collect::<Vec<&str>>(),
        "assumptions_remaining": option.assumptions_remaining.iter().map(AsRef::as_ref).collect::<Vec<&str>>(),
        "cost": {
            "units": option.cost.units,
            "unit": option.cost.unit_label.as_ref(),
            "sample_budget": option.cost.sample_budget,
        },
        "value": option.value.as_ref().map(|v| json!({
            "evsi": v.evsi,
            "evpi": v.evpi,
            "mc_stderr": v.mc_stderr,
            "integration": v.integration,
            "study_cost_utility": v.study_cost_utility,
            "net_value": v.net_value,
            "provider_trust": v.provider_trust,
        })),
        "value_note": option.value_note,
        "rank_uncertain": option.rank_uncertain,
    })
}

fn plan_json(plan: &EvidencePlan, names: &[String]) -> Value {
    let status = plan.status();
    // The deprecated `calibration` key stays until 4.0; `measurement` replaces it.
    #[allow(deprecated)]
    let calibration = plan.calibration();
    json!({
        "outcome": plan.outcome.as_str(),
        "reason": status.map(|(code, _)| code),
        "detail": status.map(|(_, detail)| detail),
        "inference_claim": "none",
        "ranking_guarantee": plan.ranking_guarantee(),
        "calibration": calibration,
        "measurement": crate::measurement_api::measurement_value(&plan.measurement()),
        "cost_unit": plan.cost_unit.as_ref(),
        "basis": plan.basis.as_str(),
        "cost_map": plan.cost_map.as_ref().map(|m| json!({
            "cost_unit": m.cost_unit, "utility_unit": m.utility_unit,
            "utility_per_cost": m.utility_per_cost,
        })),
        "utility_unit": plan.utility_unit,
        "value_identity": plan.value_identity,
        "identity": plan.identity(),
        "routes": plan.routes.iter().map(|r| json!({
            "family": r.family,
            "contract": r.contract,
            "obligations": r.obligations.iter().map(|o| obligation_json(o, names)).collect::<Vec<_>>(),
            "budget": {
                "unevaluated_total": r.budget.unevaluated_total,
                "stop": r.budget.stop,
                "beyond_declared_depth": r.budget.beyond_declared_depth,
            },
        })).collect::<Vec<_>>(),
        "unverified": plan.unverified.iter().map(|u| json!({
            "route": u.route.as_ref(),
            "obligations": u.obligations.iter().map(AsRef::as_ref).collect::<Vec<&str>>(),
            "reason": u.reason.as_ref(),
        })).collect::<Vec<_>>(),
        "options": plan.options.iter().map(option_json).collect::<Vec<_>>(),
    })
}

/// The variables whose measurement or setting a verified study relies on: the ranker's
/// unlock list, derived from the repair reports instead of declared by hand.
fn unlocks_json(
    reports: &[antecedent::design::RepairReport],
    candidates: &[antecedent::design::DurableStudyCandidate],
    observed: &[VariableId],
    names: &[String],
) -> Value {
    let mut variables: Vec<VariableId> = Vec::new();
    let mut verified: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    for report in reports {
        let unlocks = antecedent::design::verified_unlocks(report, candidates, observed);
        variables.extend(unlocks.variables);
        verified.extend(unlocks.verified);
    }
    variables.sort_unstable_by_key(|v| v.raw());
    variables.dedup();
    json!({
        "variables": names_of(names, &variables),
        "ids": variables.iter().map(|v| v.raw()).collect::<Vec<_>>(),
        "verified": candidates.iter().enumerate()
            .filter(|(i, _)| verified.contains(i))
            .map(|(_, c)| c.label.as_ref())
            .collect::<Vec<&str>>(),
        "unverified": candidates.iter().enumerate()
            .filter(|(i, _)| !verified.contains(i))
            .map(|(_, c)| c.label.as_ref())
            .collect::<Vec<&str>>(),
    })
}

/// A failed identification and the theorem routes a study could repair.
#[pyclass(skip_from_py_object)]
pub(crate) struct FailureStage {
    graph: CoreAdmg,
    finding: Option<SensitivityFinding>,
    pub(crate) routes: FailureRoutes,
    pub(crate) observed: Vec<VariableId>,
    pub(crate) names: Vec<String>,
    population: String,
    treatment: VariableId,
    outcome: VariableId,
}

#[pymethods]
impl FailureStage {
    /// `failure`.
    #[getter]
    #[allow(clippy::unused_self, reason = "PyO3 instance-property getter preserves the Python ABI")]
    fn family(&self) -> &'static str {
        "failure"
    }

    /// The failed contract's stable identity.
    #[getter]
    fn contract_id(&self) -> String {
        format!(
            "failure:{}:treatment={}:outcome={}",
            self.population,
            self.treatment.raw(),
            self.outcome.raw()
        )
    }

    /// The theorem routes a study could repair, then the routes no checker decides.
    #[getter]
    fn routes(&self) -> Vec<String> {
        let mut out: Vec<String> =
            self.routes.routes.iter().map(|r| r.family().family_id().to_owned()).collect();
        out.extend(self.routes.unverified().iter().map(|u| u.route.to_string()));
        out
    }

    /// Every variable name a candidate may use: the graph's, the unmeasured common
    /// causes of its bidirected edges and the sensitivity confounder.
    #[getter]
    fn variable_names(&self) -> Vec<String> {
        self.names.clone()
    }

    /// Bind the checked failure to the compiled obligations terminal. The
    /// identification gate has already checked the observed projection, while
    /// obligation derivation needs the original graph and its latent variables.
    fn prepare_obligations(&self) -> PyResult<PreparedObligations> {
        let ctx = execution_context(0, None, None);
        let program = compile_evidence_obligations(
            failed_effect(self.treatment, self.outcome),
            self.graph.clone(),
            self.observed.clone(),
            &self.population,
            self.finding,
            &ctx,
        )
        .map_err(crate::py_err)?;
        Ok(PreparedObligations { program, names: self.names.clone() })
    }

    /// The unresolved obligations of every route, each with its proof step.
    ///
    /// Scientific coordinates are declared on a single-route contract; here a
    /// non-empty declaration refuses.
    #[pyo3(signature = (quantities_json=None))]
    fn obligations(&self, py: Python<'_>, quantities_json: Option<&str>) -> PyResult<Py<PyAny>> {
        if let Some(text) = quantities_json {
            let declared: serde_json::Map<String, Value> =
                crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?).map_err(|e| {
                    crate::value_err(format!("invalid coordinate declaration: {e}"))
                })?;
            if !declared.is_empty() {
                return Err(crate::value_err(
                    "declare scientific coordinates on a single-route contract, not on a failure",
                ));
            }
        }
        let values: Vec<Value> =
            self.routes.obligations().iter().map(|o| obligation_json(o, &self.names)).collect();
        crate::transport_z_api::to_py_json(py, &Value::Array(values))
    }

    /// The evidence-gathering next actions those obligations imply: `measure_variable`,
    /// `run_experiment`, `find_instrument` and `collect_panel`. An assumption obligation
    /// yields no action, because no study satisfies it.
    fn next_actions(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let actions = failure_next_actions(&self.routes.obligations(), &self.observed, &self.names);
        let values: Vec<Value> = actions
            .iter()
            .map(|a| json!({ "id": a.id.as_ref(), "description": a.description.as_ref() }))
            .collect();
        crate::transport_z_api::to_py_json(py, &Value::Array(values))
    }

    /// The failure as a capability report: the evidence-gathering `next_actions`, one
    /// supported `neighbors` entry per repairing route family, and one `unmet_obligations`
    /// entry per obligation (an assumption is `uncheckable`: no study establishes it),
    /// shaped as the host record's members.
    fn capability_report(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let obligations = self.routes.obligations();
        let parts = failure_capability_parts(&obligations, &self.observed, &self.names);
        let value = json!({
            "next_actions": parts
                .next_actions
                .iter()
                .map(|a| json!({ "id": a.id.as_ref(), "description": a.description.as_ref() }))
                .collect::<Vec<_>>(),
            "neighbors": antecedent::host::neighbor_records(&parts.neighbors),
            "unmet_obligations":
                antecedent::host::unmet_obligation_records(&parts.unmet_obligations),
        });
        crate::transport_z_api::to_py_json(py, &value)
    }

    /// The unfinished studies those obligations determine.
    fn templates(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let generation = generate_candidates(&self.routes.obligations());
        crate::transport_z_api::to_py_json(py, &generation_json(&generation, &self.names))
    }

    /// Bind the declaration without executing a repair or valuation.
    #[pyo3(signature = (candidates_json, objective, *, max_operations, max_depth, memory_bytes=None, value_json=None, cancel=None))]
    #[allow(clippy::too_many_arguments)] // Mirrors the Python signature.
    fn prepare(
        &self,
        py: Python<'_>,
        candidates_json: &str,
        objective: &str,
        max_operations: usize,
        max_depth: usize,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        value_json: Option<&str>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PreparedEvidenceSearch> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let request = plan_request(
            &self.names,
            candidates_json,
            objective,
            max_operations,
            max_depth,
            memory_bytes,
            value_json,
        )?;
        let ctx = execution_context(0, memory_bytes, cancel);
        let program = crate::detach_catch(py, move || {
            prepare_over_routes(self.routes.clone(), self.names.clone(), request, &ctx)
                .map_err(|e| facade_error(&e))
        })?;
        Ok(PreparedEvidenceSearch {
            program,
            observed: self.observed.clone(),
            routes: self.routes.clone(),
            names: self.names.clone(),
        })
    }

    /// Verify every declared study on every route and order the options.
    #[pyo3(signature = (candidates_json, objective, *, max_operations, max_depth, memory_bytes=None, value_json=None, cancel=None))]
    #[allow(clippy::too_many_arguments)] // Mirrors the Python signature.
    fn plan(
        &self,
        py: Python<'_>,
        candidates_json: &str,
        objective: &str,
        max_operations: usize,
        max_depth: usize,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        value_json: Option<&str>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<EvidencePlanStage> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let request = plan_request(
            &self.names,
            candidates_json,
            objective,
            max_operations,
            max_depth,
            memory_bytes,
            value_json,
        )?;
        let routes = self.routes.clone();
        let names = self.names.clone();
        let observed = self.observed.clone();
        let (plan, generation, artifact, unlocks) = crate::detach_catch(py, move || {
            let ctx = execution_context(0, memory_bytes, cancel);
            let result = plan_over_routes(&routes, names.clone(), &request, &ctx)
                .map_err(|e| facade_error(&e))?;
            let artifact = result.artifact().cloned().map_err(Clone::clone);
            let unlocks = unlocks_json(&result.reports, &request.candidates, &observed, &names);
            Ok((result.plan, result.generation, artifact, unlocks))
        })?;
        Ok(EvidencePlanStage {
            plan,
            names: self.names.clone(),
            generation: Some(generation),
            unlocks: Some(unlocks),
            artifact,
        })
    }
}

fn plan_request(
    names: &[String],
    candidates_json: &str,
    objective: &str,
    max_operations: usize,
    max_depth: usize,
    memory_bytes: Option<u64>,
    value_json: Option<&str>,
) -> PyResult<EvidencePlanRequest> {
    let objective = match objective {
        "minimize_cost" => RepairObjective::MinimizeCost,
        "minimize_sample_budget" => RepairObjective::MinimizeSampleBudget,
        other => {
            return Err(crate::value_err(format!(
                "unknown objective {other:?}; use minimize_cost or minimize_sample_budget"
            )));
        }
    };
    let candidates = parse_candidates(names, candidates_json)?;
    let value: Option<EvidenceValueRequest> = value_json
        .map(|text| {
            crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?)
                .map_err(|e| crate::value_err(format!("invalid value declaration: {e}")))
        })
        .transpose()?;
    let request = EvidencePlanRequest {
        candidates,
        objective,
        limits: RepairLimits {
            search: SearchLimits { operations: max_operations, depth: max_depth },
            memory_limit_bytes: crate::transport_common::search_memory_cap(memory_bytes),
        },
        sensitivity: None,
        value,
    };
    Ok(request)
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedEvidenceSearch {
    program: PreparedEvidencePlan,
    observed: Vec<VariableId>,
    routes: FailureRoutes,
    names: Vec<String>,
}

#[pymethods]
impl PreparedEvidenceSearch {
    #[pyo3(signature=(*,memory_bytes=None,cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<EvidencePlanStage> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        crate::detach_catch(py, move || {
            let ctx = execution_context(0, memory_bytes, cancel);
            let cap = crate::transport_common::search_memory_cap(memory_bytes);
            let request = self.program.request();
            // The search cap participates in the question identity. Rebind when it changes.
            let result = if cap == request.limits.memory_limit_bytes {
                self.program.run(&ctx)
            } else {
                let mut changed = request.clone();
                changed.limits.memory_limit_bytes = cap;
                plan_over_routes(&self.routes, self.names.clone(), &changed, &ctx)
            }
            .map_err(|e| facade_error(&e))?;
            Ok(EvidencePlanStage::of_result(&result, &request.candidates, &self.observed))
        })
    }
}

fn finding(sensitivity: Option<(String, f64, bool)>) -> PyResult<Option<SensitivityFinding>> {
    sensitivity
        .map(|(method, strength, robust)| {
            let method = SensitivityMethod::from_name(&method).ok_or_else(|| {
                crate::value_err(format!(
                    "unknown sensitivity method {method:?}; use e_value, omitted_variable_bias or tipping"
                ))
            })?;
            Ok(SensitivityFinding { method, strength, robust })
        })
        .transpose()
}

#[allow(clippy::too_many_arguments)]
fn failure_stage(
    graph: CoreAdmg,
    graph_names: Vec<String>,
    treatment: &str,
    outcome: &str,
    population: String,
    observed: &[String],
    sensitivity: Option<(String, f64, bool)>,
    from_observed: Option<CoreAdmg>,
) -> PyResult<FailureStage> {
    let t = resolve(&graph_names, treatment)?;
    let y = resolve(&graph_names, outcome)?;
    let observed_ids =
        observed.iter().map(|name| resolve(&graph_names, name)).collect::<PyResult<Vec<_>>>()?;
    // A plan is for a failure: the complete ID algorithm must not identify the effect from the
    // observed variables (the latent projection of the graph onto them when some are not), or
    // a non-robust sensitivity finding must say that an unmeasured confounder would overturn
    // the conclusion the graph identifies.
    let finding = finding(sensitivity)?;
    let overturned = finding.as_ref().is_some_and(|found| !found.robust);
    if !overturned {
        let identification_graph = from_observed.as_ref().unwrap_or(&graph);
        let ctx = execution_context(0, None, None);
        let flag = compile_graph_identification(identification_graph.clone(), t, y, &ctx)
            .map_err(crate::py_err)?
            .execute(&ctx);
        match flag {
            Ok(GraphIdentFlag::Unidentified) => {}
            Ok(GraphIdentFlag::Identified) => {
                return Err(crate::refusal(
                    antecedent::reason::reason_code!("invalid_argument"),
                    "identification_repair.not_a_failure: the effect is identified by the graph; \
                     there is no gap to plan for",
                ));
            }
            Err(error) => return Err(structure_refusal(error)),
        }
    }
    let result = failed_effect(t, y);
    let routes = failure_routes(&result, &graph, &observed_ids, &population, finding.as_ref())
        .map_err(|e| crate::refusal(e.code, format!("{}: {}", e.detail, e.message)))?;
    let study_names: Vec<Arc<str>> = graph_names.iter().map(|n| Arc::from(n.as_str())).collect();
    let names = variable_names(&study_names, &routes, &graph);
    Ok(FailureStage {
        graph,
        finding,
        routes,
        observed: observed_ids,
        names,
        population,
        treatment: t,
        outcome: y,
    })
}

fn failed_effect(t: VariableId, y: VariableId) -> IdentificationResult {
    IdentificationResult::not_identified(
        CausalQuery::average_effect(AverageEffectQuery::binary_ate(t, y)),
        DerivationTrace::default(),
        AssumptionSet::new(),
        IdentificationPerformanceRecord::default(),
    )
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedObligations {
    program: CompiledEvidenceObligations,
    names: Vec<String>,
}

#[pymethods]
impl PreparedObligations {
    fn run(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ctx = execution_context(0, None, None);
        let obligations =
            py.detach(|| self.program.execute(&ctx)).map_err(|error| match error {
                TerminalError::Kernel(e) => {
                    crate::refusal(e.code, format!("{}: {}", e.detail, e.message))
                }
                TerminalError::Refused(e) => crate::py_err(e),
            })?;
        let values = obligations.iter().map(|o| obligation_json(o, &self.names)).collect();
        crate::transport_z_api::to_py_json(py, &Value::Array(values))
    }
}

/// Freeze the failed identification of a directed graph.
#[pyfunction]
#[pyo3(signature = (graph, treatment, outcome, population, observed, sensitivity=None))]
fn evidence_failure_dag(
    graph: PyRef<'_, Dag>,
    treatment: &str,
    outcome: &str,
    population: String,
    observed: Vec<String>,
    sensitivity: Option<(String, f64, bool)>,
) -> PyResult<FailureStage> {
    let admg = CoreAdmg::from_dag(&graph.dag).map_err(|e| crate::value_err(e.to_string()))?;
    // A variable that is not observed is latent: the effect is identified only when the
    // projection of the graph onto the observed variables identifies it.
    let projected = if observed.len() < graph.names.len()
        && observed.iter().any(|name| name == treatment)
        && observed.iter().any(|name| name == outcome)
    {
        let dense = observed
            .iter()
            .map(|name| {
                let id = resolve(&graph.names, name)?;
                antecedent::graph::DenseNodeId::try_from_usize(id.raw() as usize)
                    .map_err(|e| crate::value_err(e.to_string()))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Some(
            antecedent::graph::latent_project(&graph.dag, &dense)
                .map_err(|e| crate::value_err(e.to_string()))?,
        )
    } else {
        None
    };
    failure_stage(
        admg,
        graph.names.clone(),
        treatment,
        outcome,
        population,
        &observed,
        sensitivity,
        projected,
    )
}

/// Freeze the failed identification of a graph with bidirected edges.
#[pyfunction]
#[pyo3(signature = (graph, treatment, outcome, population, observed, sensitivity=None))]
fn evidence_failure_admg(
    graph: PyRef<'_, Admg>,
    treatment: &str,
    outcome: &str,
    population: String,
    observed: Vec<String>,
    sensitivity: Option<(String, f64, bool)>,
) -> PyResult<FailureStage> {
    let names = graph.names.clone();
    let aligned = graph.aligned_to_names(&names)?;
    failure_stage(aligned, names, treatment, outcome, population, &observed, sensitivity, None)
}

/// A finished plan: the ordered options, the routes behind them and the artifact.
#[pyclass(skip_from_py_object)]
pub(crate) struct EvidencePlanStage {
    plan: EvidencePlan,
    names: Vec<String>,
    generation: Option<CandidateGeneration>,
    unlocks: Option<Value>,
    artifact: Result<EvidencePlanArtifact, EvidencePlanArtifactError>,
}

impl EvidencePlanStage {
    /// The stage of a plan the descriptive fallback produced, read like one declared on a
    /// failure contract: the options, the routes behind them, the unlocks and the artifact.
    pub(crate) fn of_result(
        result: &antecedent::analysis::evidence_plan::EvidencePlanResult,
        candidates: &[antecedent::design::DurableStudyCandidate],
        observed: &[VariableId],
    ) -> Self {
        Self {
            plan: result.plan.clone(),
            names: result.names.clone(),
            generation: Some(result.generation.clone()),
            unlocks: Some(unlocks_json(&result.reports, candidates, observed, &result.names)),
            artifact: result.artifact().cloned().map_err(Clone::clone),
        }
    }
}

#[pymethods]
impl EvidencePlanStage {
    /// `closing`, `none_certified` or `budget_exhausted`.
    #[getter]
    fn outcome(&self) -> &'static str {
        self.plan.outcome.as_str()
    }

    /// The whole plan as a dictionary spelled in variable names.
    fn report(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut report = plan_json(&self.plan, &self.names);
        if let Value::Object(map) = &mut report {
            if let Some(generation) = &self.generation {
                map.insert("generation".to_owned(), generation_json(generation, &self.names));
            }
            if let Some(unlocks) = &self.unlocks {
                map.insert("unlocks".to_owned(), unlocks.clone());
            }
        }
        crate::transport_z_api::to_py_json(py, &report)
    }

    /// Export the plan as a portable, independently replayable artifact.
    fn export(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyBytes>> {
        let artifact = self.artifact.as_ref().map_err(artifact_error)?;
        let bytes = artifact.to_bytes("evidence-plan").map_err(|e| artifact_error(&e))?;
        let framed = frame_named_artifact(EVIDENCE_PLAN_PREFIX, &self.names, bytes)?;
        let container = crate::transport_common::export_framed(
            EVIDENCE_PLAN_PREFIX,
            &serde_json::json!(self.plan.identity()),
            &framed,
        )?;
        Ok(pyo3::types::PyBytes::new(py, &container).unbind())
    }
}

/// Replay an exported evidence plan under the consumer's limits and return it.
#[pyfunction]
#[pyo3(signature = (artifact, *, max_operations=None, max_depth=None, memory_bytes=None, cancel=None))]
fn consume_evidence_plan(
    py: Python<'_>,
    artifact: &[u8],
    max_operations: Option<crate::bridge::Limit<usize>>,
    max_depth: Option<crate::bridge::Limit<usize>>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<EvidencePlanStage> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let max_operations = max_operations.map(crate::bridge::Limit::get);
    let max_depth = max_depth.map(crate::bridge::Limit::get);
    let (names, bytes) = unframe_named_artifact_within(
        EVIDENCE_PLAN_PREFIX,
        artifact,
        "evidence plan",
        memory_bytes,
    )?;
    crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_bytes, cancel);
        let limits = RepairConsumeLimits {
            operations: max_operations,
            depth: max_depth,
            memory_limit_bytes: memory_bytes,
        };
        let stored = EvidencePlanArtifact::from_bytes_within(&bytes, &ctx)
            .map_err(|e| artifact_error(&e))?;
        let plan = stored.consume(limits, &ctx).map_err(|e| artifact_error(&e))?;
        Ok(EvidencePlanStage { plan, names, generation: None, unlocks: None, artifact: Ok(stored) })
    })
}

/// The identification flags of a weighted graph posterior, derived by running the
/// complete ID algorithm on each structure (and, for an experiment that sets
/// `interventions`, on each mutilated structure).
#[pyfunction]
#[pyo3(signature = (graphs, weights, keys, treatment, outcome, interventions=None))]
fn identify_structure_posterior(
    graphs: Vec<PyRef<'_, Admg>>,
    weights: Vec<f64>,
    keys: Vec<u64>,
    treatment: &str,
    outcome: &str,
    interventions: Option<Vec<String>>,
) -> PyResult<(Vec<bool>, Option<Vec<bool>>)> {
    prepare_structure_posterior(graphs, weights, keys, treatment, outcome, interventions)?.run()
}

/// The identification flags of a weighted graph posterior, derived by running the
/// complete ID algorithm on each structure (and, for an experiment that sets
/// `interventions`, on each mutilated structure).
#[pyfunction]
#[pyo3(signature = (graphs, weights, keys, treatment, outcome, interventions=None))]
fn prepare_structure_posterior(
    graphs: Vec<PyRef<'_, Admg>>,
    weights: Vec<f64>,
    keys: Vec<u64>,
    treatment: &str,
    outcome: &str,
    interventions: Option<Vec<String>>,
) -> PyResult<PreparedStructurePosterior> {
    if graphs.is_empty() || graphs.len() != weights.len() || graphs.len() != keys.len() {
        return Err(crate::value_err("declare one weight and one key per structure"));
    }
    let names = graphs[0].names.clone();
    let t = resolve(&names, treatment)?;
    let y = resolve(&names, outcome)?;
    let mut samples = Vec::with_capacity(graphs.len());
    for ((graph, weight), key) in graphs.iter().zip(&weights).zip(&keys) {
        samples.push(GraphPosteriorSample {
            weight: *weight,
            key: *key,
            graph: graph.aligned_to_names(&names)?,
        });
    }

    let mut unknown = None;
    let targets = if let Some(targets) = interventions {
        let mut ids = Vec::with_capacity(targets.len());
        for name in targets {
            if !names.contains(&name) {
                unknown = Some(name);
                break;
            }
            ids.push(resolve(&names, &name)?);
        }
        unknown.is_none().then_some(ids)
    } else {
        None
    };
    let ctx = execution_context(0, None, None);
    let program =
        compile_structure_identification(samples, t, y, targets, &ctx).map_err(crate::py_err)?;
    Ok(PreparedStructurePosterior { program, unknown })
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedStructurePosterior {
    program: antecedent::analysis::design_planning_programs::CompiledStructureIdentification,
    unknown: Option<String>,
}

#[pymethods]
impl PreparedStructurePosterior {
    fn run(&self) -> PyResult<(Vec<bool>, Option<Vec<bool>>)> {
        let ctx = execution_context(0, None, None);
        let readout = self.program.execute(&ctx).map_err(structure_refusal)?;
        // A refused posterior takes precedence over an unknown intervention target.
        if let Some(name) = &self.unknown {
            return Err(crate::value_err(format!("unknown variable {name}")));
        }
        let flags = |flags: &[GraphIdentFlag]| {
            flags.iter().map(|flag| *flag == GraphIdentFlag::Identified).collect::<Vec<_>>()
        };
        Ok((
            flags(&readout.posterior.identified[..]),
            readout.under_intervention.as_deref().map(flags),
        ))
    }
}

/// The Python exception of a refused structure identification: the identifier's registered
/// reason code and `structure_identification.*` detail, or the compiler's refusal.
fn structure_refusal(error: TerminalError<StructureIdentificationError>) -> PyErr {
    match error {
        TerminalError::Kernel(e) => crate::refusal(e.code, format!("{}: {}", e.detail, e.message)),
        TerminalError::Refused(e) => crate::py_err(e),
    }
}

/// Reason codes of the identification-class refusals the opt-in descriptive fallback converts.
#[pyfunction]
fn identification_refusal_codes() -> Vec<String> {
    antecedent::IDENTIFICATION_REFUSAL_CODES.iter().map(|code| (*code).to_owned()).collect()
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedEvidenceSearch>()?;
    module.add_class::<PreparedStructurePosterior>()?;
    module.add_function(wrap_pyfunction!(prepare_structure_posterior, module)?)?;
    module.add_class::<PreparedObligations>()?;
    module.add_class::<FailureStage>()?;
    module.add_class::<EvidencePlanStage>()?;
    module.add_function(wrap_pyfunction!(evidence_failure_dag, module)?)?;
    module.add_function(wrap_pyfunction!(evidence_failure_admg, module)?)?;
    module.add_function(wrap_pyfunction!(consume_evidence_plan, module)?)?;
    module.add_function(wrap_pyfunction!(identify_structure_posterior, module)?)?;
    module.add_function(wrap_pyfunction!(identification_refusal_codes, module)?)?;
    Ok(())
}
