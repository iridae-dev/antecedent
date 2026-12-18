//! Python bindings for bounded single-source point-only z-transport.
use crate::transport_common::{
    RegimeCheck, assignment_from_pairs, error, execution_context, frame_named_artifact, parse_laws,
    resolve, serialization_error, unframe_named_artifact_within,
};
use crate::{graphs::Admg, transport_interference_api::parse_catalog};
use antecedent::analysis::design_planning_programs::{
    CompiledZTransportEvidencePlan, CompiledZTransportFailureSnapshot, TerminalError,
    compile_z_transport_evidence_plan, compile_z_transport_failure_snapshot,
};
use antecedent::analysis::z_transport_sensitivity_program::{
    CompiledZTransportMechanismSensitivity, compile_z_transport_mechanism_sensitivity,
};
use antecedent::design::{
    CandidateDesign, DesignCost, ExperimentPlan, MeasurementPlan, TransportEvidenceCandidate,
    ZTransportCandidateOutcome, ZTransportFailureSnapshot, ZTransportFailureSnapshotWire,
    ZTransportPlanSpec, ZTransportPlanningError,
};
use antecedent::estimate::ExactEvaluationLimits;
use antecedent::graph::SelectionDiagram;
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
use antecedent::identify::{
    ComponentFactorization, SidLimits, TwoSourceZTransportDecision, TwoSourceZTransportQuery,
    ZTransportDecision, ZTransportDerivation, ZTransportLimitsReceipt, ZTransportMissingEvidence,
    ZTransportObstruction, ZTransportOutcome, ZTransportQuery, ZTransportResult,
    ZTransportSourceSpec, bind_z_transport_catalog, decide_two_source_z_transport,
    decide_z_transport_inspecting, identify_z_transport,
};
use antecedent::io::z_transport_artifact::{ZTransportArtifactWire, ZTransportConsumeLimits};
use antecedent::prelude::{ExecutionContext, Value, VariableId};
use antecedent::query::EvidenceCatalogDelta;
use pyo3::prelude::*;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Magic prefix of a portable z-transport point artifact: the io crate's
/// versioned CBOR wire, framed with the variable names it was built under.
pub(crate) const Z_TRANSPORT_PREFIX: &[u8] = b"ANTECEDENT-Z-TRANSPORT\x01";

/// Resource limits a stage was identified under; every later call inherits them.
#[derive(Clone, Copy)]
struct StageLimits {
    max_steps: usize,
    max_depth: usize,
    max_support_rows: usize,
    memory_bytes: Option<u64>,
}

impl StageLimits {
    /// The identification search limits every decision, snapshot and replay
    /// made from the stage verifies under.
    const fn sid(self) -> SidLimits {
        SidLimits { steps: self.max_steps, depth: self.max_depth }
    }

    /// A production context under the stage's memory limit.
    fn context(self, cancel: Option<crate::PyCancellationToken>) -> ExecutionContext {
        execution_context(0, self.memory_bytes, cancel)
    }
}

/// Consumer-side limits for replaying a portable artifact. Nothing the
/// artifact stores raises them; `None` derives the bound from the execution context.
fn consume_limits(
    max_operations: usize,
    max_depth: usize,
    max_support_rows: Option<usize>,
    max_laws: Option<usize>,
    max_law_cells: Option<usize>,
) -> ZTransportConsumeLimits {
    ZTransportConsumeLimits {
        evaluation: ExactEvaluationLimits { operations: max_operations, depth: max_depth },
        max_support_rows,
        max_laws,
        max_law_cells,
    }
}

/// The stage's checked derivation, or a not-certified refusal.
fn certified(result: ZTransportResult) -> PyResult<Box<ZTransportDerivation>> {
    match result {
        ZTransportResult::Identified(proof) => Ok(proof),
        ZTransportResult::NotCertified { reason, .. } => Err(crate::refusal(
            antecedent::reason::reason_code!("transport_not_certified"),
            format!("zTR refused: {reason}"),
        )),
    }
}

/// Refuse a law set that is not an empirical plug-in table.
fn require_empirical_counts(data: &antecedent::estimate::ExactTransportData) -> PyResult<()> {
    if data.laws().iter().any(|law| law.empirical_counts().is_none()) {
        return Err(crate::refusal(
            antecedent::reason::reason_code!("transport_missing_provider"),
            "z_transport.empirical_counts_required",
        ));
    }
    Ok(())
}

/// Keep externally named regime handles stable when a catalog adds a row.
/// `parse_catalog` assigns compact IDs in name order, so inserting a proposed
/// row could otherwise renumber every existing binding in the hypothetical or
/// arriving catalog.
fn align_catalog_regime_ids(
    base: &antecedent::query::EvidenceCatalog,
    catalog: &antecedent::query::EvidenceCatalog,
) -> PyResult<antecedent::query::EvidenceCatalog> {
    use antecedent::schema::RegimeId;

    let mut aligned = catalog.clone();
    let mut remap = Vec::<(RegimeId, RegimeId)>::new();
    let mut used = base.regimes.iter().map(|regime| regime.id.raw()).collect::<Vec<_>>();
    let mut next = used.iter().copied().max().map_or(0, |id| id.saturating_add(1));

    for regime in Arc::make_mut(&mut aligned.regimes) {
        let previous = regime.id;
        let target = if let Some(existing) =
            base.regimes.iter().find(|candidate| candidate.label == regime.label)
        {
            let mut comparable = regime.clone();
            comparable.id = existing.id;
            if comparable != *existing {
                return Err(crate::value_err("catalog changed an existing regime contract"));
            }
            existing.id
        } else {
            while used.contains(&next) {
                next =
                    next.checked_add(1).ok_or_else(|| crate::value_err("regime IDs exhausted"))?;
            }
            let id = RegimeId::from_raw(next);
            used.push(next);
            next = next.saturating_add(1);
            id
        };
        remap.push((previous, target));
        regime.id = target;
    }
    for binding in Arc::make_mut(&mut aligned.bindings) {
        binding.regime = remap
            .iter()
            .find_map(|(previous, target)| (*previous == binding.regime).then_some(*target))
            .ok_or_else(|| crate::value_err("catalog binding references an unknown regime"))?;
    }
    aligned.validate().map_err(error)?;
    Ok(aligned)
}

/// JSON for one bounded `TRz` decision, with missing evidence spelled in
/// variable names and as a structured object rather than a debug dump.
fn decision_json(
    decision: &ZTransportDecision,
    catalog: &antecedent::query::EvidenceCatalog,
    names: &[String],
) -> serde_json::Value {
    let mut value = decision_body(decision, catalog, names);
    value["identification_status"] = decision.identification_status().as_str().into();
    value
}

fn decision_body(
    decision: &ZTransportDecision,
    catalog: &antecedent::query::EvidenceCatalog,
    names: &[String],
) -> serde_json::Value {
    match decision {
        ZTransportDecision::Identified(proof) => serde_json::json!({
            "outcome": "identified",
            "proof": proof.to_record(),
            "inspection": proof.inspect_proof(catalog),
        }),
        ZTransportDecision::ProvenNonTransportable(obstruction) => serde_json::json!({
            "outcome": "proven_non_transportable",
            "obstruction": obstruction.to_record(),
        }),
        ZTransportDecision::MissingEvidence { missing } => {
            let (kind, detail, structured) = match missing {
                ZTransportMissingEvidence::UnassignedControllable { variable } => {
                    let name = names[variable.as_usize()].as_str();
                    (
                        "unassigned_controllable",
                        format!("the experiment on {name} names no level for line 10 exchange"),
                        serde_json::json!({"kind": "unassigned_controllable", "variable": name}),
                    )
                }
                ZTransportMissingEvidence::CitedFactor { detail } => {
                    let detail = crate::transport_common::resolve_variable_ids(detail, names);
                    (
                        "cited_factor",
                        format!("the cited joint law {detail} is not supplied"),
                        serde_json::json!({"kind": "cited_factor", "detail": detail}),
                    )
                }
            };
            serde_json::json!({
                "outcome": "missing_evidence",
                "reason": "z_transport.missing_evidence",
                "kind": kind,
                "detail": detail,
                "missing": structured,
            })
        }
        ZTransportDecision::NotCertified { reason, inspection } => serde_json::json!({
            "outcome": "not_certified",
            "reason": reason,
            "inspection": {
                "kind": inspection.kind,
                // The bounded search built no expression, so no proof graph
                // exists; the explored rule trace is the honest region record.
                "explored_rules": inspection.explored_rules,
                "steps_explored": inspection.steps_explored,
                "depth_reached": inspection.depth_reached,
                "proof_graph": serde_json::Value::Null,
            },
        }),
    }
}

/// JSON for a limits receipt, plus the memory limit the stage ran under (the
/// core receipt tracks only step and depth limits).
fn limits_receipt_json(
    receipt: &ZTransportLimitsReceipt,
    memory_bytes: Option<u64>,
) -> serde_json::Value {
    serde_json::json!({
        "outcome": "exhausted",
        "identification_status": antecedent::query::TransportOutcomeKind::BudgetCancel.as_str(),
        "limits_receipt": {
            "budget": receipt.budget,
            "steps_limit": receipt.steps_limit,
            "depth_limit": receipt.depth_limit,
            "memory_limit_bytes": memory_bytes,
            "steps_consumed": receipt.steps_consumed,
            "depth_reached": receipt.depth_reached,
            "explored_rules": receipt.explored_rules,
        },
    })
}

pub(crate) fn to_py_json(py: Python<'_>, value: &serde_json::Value) -> PyResult<Py<PyAny>> {
    Ok(py.import("json")?.call_method1("loads", (value.to_string(),))?.unbind())
}

fn py_bytes(py: Python<'_>, bytes: &[u8]) -> Py<pyo3::types::PyBytes> {
    pyo3::types::PyBytes::new(py, bytes).unbind()
}

#[pyclass(skip_from_py_object)]
struct ZTransportStage {
    result: ZTransportResult,
    graph: Admg,
    diagram: SelectionDiagram,
    query: ZTransportQuery,
    limits: StageLimits,
}

impl ZTransportStage {
    /// The checked derivation, or the stage's own refusal.
    fn identified(&self) -> PyResult<ZTransportDerivation> {
        certified(self.result.clone()).map(|proof| proof.as_ref().clone())
    }

    /// Prepare the exact or empirical plugin point route on the checked proof.
    #[allow(clippy::too_many_arguments)]
    #[allow(
        deprecated,
        reason = "the Python binding of the deprecated direct path; the Python function warns"
    )]
    fn prepare(
        &self,
        py: Python<'_>,
        catalog: &Bound<'_, PyAny>,
        laws: &Bound<'_, PyAny>,
        assignments: BTreeMap<String, f64>,
        empirical: bool,
        max_operations: usize,
        max_depth: usize,
        max_support_rows: Option<usize>,
        memory_bytes: Option<u64>,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PreparedZTransportStage> {
        let proof = self.identified()?;
        let catalog = parse_catalog(catalog, &self.graph)?;
        let max_support_rows = max_support_rows.unwrap_or(self.limits.max_support_rows);
        let memory_bytes = memory_bytes.or(self.limits.memory_bytes);
        let data = parse_laws(laws, &catalog, &self.graph, max_support_rows, RegimeCheck::Strict)?;
        if empirical {
            require_empirical_counts(&data)?;
        }
        let request = assignment_from_pairs(&self.graph.names, assignments)?;
        let diagram = self.diagram.clone();
        let query = self.query.clone();
        let named_graph = self.graph.clone();
        crate::detach_catch(py, move || {
            let ctx = execution_context(seed, memory_bytes, cancel);
            let functional =
                bind_z_transport_catalog(&diagram, &query, &proof, &catalog).map_err(error)?;
            PreparedZTransportStage::build(
                diagram,
                functional,
                data,
                request,
                empirical,
                ExactEvaluationLimits { operations: max_operations, depth: max_depth },
                &ctx,
                named_graph,
                catalog,
                max_support_rows,
                memory_bytes,
                seed,
            )
        })
    }
}

#[pymethods]
impl ZTransportStage {
    /// Decide the bounded theorem against the actual complete catalog.
    /// A missing experiment is reported separately from a checked obstruction.
    #[pyo3(signature=(catalog, *, max_steps=None, max_depth=None, memory_bytes=None, cancel=None))]
    #[allow(
        deprecated,
        reason = "the Python binding of the deprecated direct path; the Python function warns"
    )]
    fn decide(
        &self,
        py: Python<'_>,
        catalog: &Bound<'_, PyAny>,
        max_steps: Option<crate::bridge::Limit<usize>>,
        max_depth: Option<crate::bridge::Limit<usize>>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Py<PyAny>> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let max_steps = max_steps.map(crate::bridge::Limit::get);
        let max_depth = max_depth.map(crate::bridge::Limit::get);
        let catalog = parse_catalog(catalog, &self.graph)?;
        let limits = SidLimits {
            steps: max_steps.unwrap_or(self.limits.max_steps),
            depth: max_depth.unwrap_or(self.limits.max_depth),
        };
        let memory_bytes = memory_bytes.or(self.limits.memory_bytes);
        let diagram = self.diagram.clone();
        let query = self.query.clone();
        let names = self.graph.names.clone();
        let value = crate::detach_catch(py, move || {
            let ctx = execution_context(0, memory_bytes, cancel);
            match decide_z_transport_inspecting(&diagram, &query, &catalog, limits, &ctx)
                .map_err(error)?
            {
                ZTransportOutcome::Decided(decision) => {
                    Ok(decision_json(&decision, &catalog, &names))
                }
                // A budget or cancellation is surfaced as an inspectable limits
                // receipt rather than an opaque exhaustion error.
                ZTransportOutcome::Exhausted(receipt) => {
                    Ok(limits_receipt_json(&receipt, memory_bytes))
                }
            }
        })?;
        to_py_json(py, &value)
    }

    /// Identification status in the shared transport vocabulary: `identified`,
    /// `proven_non_transportable`, `missing_evidence`, `not_certified` or
    /// `budget_cancel`. `outcome` keeps its earlier spelling.
    #[getter]
    fn identification_status(&self) -> &'static str {
        self.result.identification_status().as_str()
    }
    #[getter]
    fn outcome(&self) -> &'static str {
        match &self.result {
            ZTransportResult::Identified(_) => "identified",
            ZTransportResult::NotCertified { .. } => "not_certified",
        }
    }
    #[getter]
    fn reason(&self) -> Option<&'static str> {
        match &self.result {
            ZTransportResult::Identified(_) => None,
            ZTransportResult::NotCertified { reason, .. } => Some(reason),
        }
    }

    /// Structured inspection of a not-certified identification: the typed reason
    /// the bounded search stopped, the recursive rules it explored, and how far
    /// it reached. `None` when the stage identified. The search produced no
    /// expression, so this is the explored region, not a proof graph.
    #[getter]
    fn not_certified_inspection(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.result {
            ZTransportResult::Identified(_) => Ok(None),
            ZTransportResult::NotCertified { inspection, .. } => {
                let value = serde_json::json!({
                    "kind": inspection.kind,
                    "explored_rules": inspection.explored_rules,
                    "steps_explored": inspection.steps_explored,
                    "depth_reached": inspection.depth_reached,
                    "proof_graph": serde_json::Value::Null,
                });
                Ok(Some(to_py_json(py, &value)?))
            }
        }
    }

    /// Export the exact failure state used when assessing candidate studies.
    /// The snapshot is taken under the stage's identification limits.
    #[pyo3(signature=(catalog, *, cancel=None))]
    fn failure_snapshot(
        &self,
        py: Python<'_>,
        catalog: &Bound<'_, PyAny>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Py<pyo3::types::PyBytes>> {
        self.prepare_failure_snapshot(py, catalog, cancel.clone())?.run(py, cancel)
    }

    #[pyo3(signature=(catalog, *, cancel=None))]
    fn prepare_failure_snapshot(
        &self,
        py: Python<'_>,
        catalog: &Bound<'_, PyAny>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PreparedZFailureSnapshot> {
        let catalog = parse_catalog(catalog, &self.graph)?;
        let diagram = self.diagram.clone();
        let query = self.query.clone();
        let limits = self.limits;
        // Lowering only encodes the declaration. Keep the interruptible worker for execution.
        let ctx = limits.context(cancel);
        let program = py
            .detach(move || {
                compile_z_transport_failure_snapshot(diagram, query, catalog, limits.sid(), &ctx)
            })
            .map_err(crate::py_err)?;
        Ok(PreparedZFailureSnapshot { program, limits })
    }

    /// Inspect every checked rule and source-factor obligation against a catalog.
    fn inspect_proof(&self, py: Python<'_>, catalog: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let proof = self.identified()?;
        let catalog = parse_catalog(catalog, &self.graph)?;
        let inspection =
            serde_json::to_value(proof.inspect_proof(&catalog)).map_err(serialization_error)?;
        to_py_json(py, &inspection)
    }

    #[pyo3(signature=(catalog, laws, assignments, *, max_operations=None, max_depth=None, max_support_rows=None, memory_bytes=None, seed=0, cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_exact(
        &self,
        py: Python<'_>,
        catalog: &Bound<'_, PyAny>,
        laws: &Bound<'_, PyAny>,
        assignments: BTreeMap<String, f64>,
        max_operations: Option<crate::bridge::Limit<usize>>,
        max_depth: Option<crate::bridge::Limit<usize>>,
        max_support_rows: Option<crate::bridge::Limit<usize>>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PreparedZTransportStage> {
        let max_operations = crate::bridge::default_operations(max_operations);
        let max_depth = crate::bridge::default_depth(max_depth);
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let max_support_rows = max_support_rows.map(crate::bridge::Limit::get);
        self.prepare(
            py,
            catalog,
            laws,
            assignments,
            false,
            max_operations,
            max_depth,
            max_support_rows,
            memory_bytes,
            seed,
            cancel,
        )
    }

    /// Prepare an empirical plugin table only when every law has counts.
    #[pyo3(signature=(catalog, laws, assignments, *, max_operations=None, max_depth=None, max_support_rows=None, memory_bytes=None, seed=0, cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_empirical(
        &self,
        py: Python<'_>,
        catalog: &Bound<'_, PyAny>,
        laws: &Bound<'_, PyAny>,
        assignments: BTreeMap<String, f64>,
        max_operations: Option<crate::bridge::Limit<usize>>,
        max_depth: Option<crate::bridge::Limit<usize>>,
        max_support_rows: Option<crate::bridge::Limit<usize>>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PreparedZTransportStage> {
        let max_operations = crate::bridge::default_operations(max_operations);
        let max_depth = crate::bridge::default_depth(max_depth);
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let max_support_rows = max_support_rows.map(crate::bridge::Limit::get);
        self.prepare(
            py,
            catalog,
            laws,
            assignments,
            true,
            max_operations,
            max_depth,
            max_support_rows,
            memory_bytes,
            seed,
            cancel,
        )
    }

    /// Plan proposed studies and return assessment JSON plus verified proposal objects.
    /// Each candidate has `id`, proposed-only `catalog`, `design_kind`, `targets`,
    /// `measured`, `cost`, `sample_budget`, `tag`, `recruitment_sampling`, and
    /// `feasibility_constraints` attributes. Proposals inherit this stage's limits.
    /// At most `max_evaluated` candidates are assessed (every candidate by
    /// default); the report's budget receipt names the rest as unevaluated.
    #[pyo3(signature=(catalog, candidates, failure_snapshot=None, *, max_evaluated=None, cancel=None))]
    fn plan_evidence(
        &self,
        py: Python<'_>,
        catalog: &Bound<'_, PyAny>,
        candidates: Vec<Py<PyAny>>,
        failure_snapshot: Option<Vec<u8>>,
        max_evaluated: Option<crate::bridge::Limit<usize>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<(String, Vec<Py<ZTransportProposalStage>>)> {
        self.prepare_evidence(
            py,
            catalog,
            candidates,
            failure_snapshot,
            max_evaluated,
            cancel.clone(),
        )?
        .run(py, cancel)
    }

    #[pyo3(signature=(catalog, candidates, failure_snapshot=None, *, max_evaluated=None, cancel=None))]
    fn prepare_evidence(
        &self,
        py: Python<'_>,
        catalog: &Bound<'_, PyAny>,
        candidates: Vec<Py<PyAny>>,
        failure_snapshot: Option<Vec<u8>>,
        max_evaluated: Option<crate::bridge::Limit<usize>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PreparedZEvidencePlan> {
        let max_evaluated = max_evaluated.map(crate::bridge::Limit::get);
        let base = parse_catalog(catalog, &self.graph)?;
        let ctx = self.limits.context(cancel);
        let expected_snapshot = crate::detach_catch(py, || {
            compile_z_transport_failure_snapshot(
                self.diagram.clone(),
                self.query.clone(),
                base.clone(),
                self.limits.sid(),
                &ctx,
            )
            .map_err(crate::py_err)?
            .execute(&ctx)
            .map_err(z_plan_error)
        })?;
        let snapshot = if let Some(bytes) = failure_snapshot {
            let wire: ZTransportFailureSnapshotWire =
                crate::bridge::from_slice_bounded(crate::bridge::admit_bytes(&bytes)?)
                    .map_err(serialization_error)?;
            let supplied = ZTransportFailureSnapshot::from_wire(&wire, self.limits.sid(), &ctx)
                .map_err(error)?;
            let expected_wire = expected_snapshot.to_wire().map_err(error)?;
            let supplied_json = serde_json::to_vec(&wire).map_err(serialization_error)?;
            let expected_json = serde_json::to_vec(&expected_wire).map_err(serialization_error)?;
            if supplied_json != expected_json {
                return Err(serialization_error(
                    "failure snapshot does not match this stage and catalog",
                ));
            }
            supplied
        } else {
            expected_snapshot
        };
        let snapshot = Arc::new(snapshot);
        let mut parsed = Vec::with_capacity(candidates.len());
        for item in candidates {
            let item = item.bind(py);
            let id: String = item.getattr("id")?.extract()?;
            let parsed_proposed = parse_catalog(&item.getattr("catalog")?, &self.graph)?;
            let proposed_catalog = align_catalog_regime_ids(&base, &parsed_proposed)?;
            if proposed_catalog.environments != base.environments
                || proposed_catalog.target_sampling != base.target_sampling
                || base.regimes.iter().any(|r| !proposed_catalog.regimes.contains(r))
                || base.bindings.iter().any(|b| !proposed_catalog.bindings.contains(b))
            {
                return Err(crate::value_err(
                    "candidate catalog must preserve the failure catalog",
                ));
            }
            let proposed_regimes = proposed_catalog
                .regimes
                .iter()
                .filter(|r| r.evidence_kind == antecedent::query::EvidenceKind::Proposed)
                .cloned()
                .collect::<Vec<_>>();
            let delta = EvidenceCatalogDelta::try_new(&base, proposed_regimes).map_err(error)?;
            let design_kind: String = item.getattr("design_kind")?.extract()?;
            let targets: Vec<String> = item.getattr("targets")?.extract()?;
            let measured: Vec<String> = item.getattr("measured")?.extract()?;
            let target_ids = targets
                .iter()
                .map(|name| resolve(&self.graph.names, name))
                .collect::<PyResult<Vec<_>>>()?;
            let measured_ids = measured
                .iter()
                .map(|name| resolve(&self.graph.names, name))
                .collect::<PyResult<Vec<_>>>()?;
            let cost_amount: f64 = item.getattr("cost")?.extract()?;
            let sample_budget: u64 = item.getattr("sample_budget")?.extract()?;
            let cost = DesignCost { amount: cost_amount, sample_budget };
            let tag: u64 = item.getattr("tag")?.extract()?;
            let design = match design_kind.as_str() {
                "intervene" => CandidateDesign::Intervene(ExperimentPlan {
                    targets: target_ids.into(),
                    cost,
                    tag,
                }),
                "measure" => CandidateDesign::Measure(MeasurementPlan {
                    variables: measured_ids.into(),
                    cost,
                    tag,
                }),
                _ => return Err(crate::value_err("design_kind must be 'intervene' or 'measure'")),
            };
            let recruitment_sampling: String = item.getattr("recruitment_sampling")?.extract()?;
            let feasibility_constraints: Vec<String> =
                item.getattr("feasibility_constraints")?.extract()?;
            parsed.push(TransportEvidenceCandidate {
                id: Arc::from(id),
                delta,
                design,
                recruitment_sampling: Arc::from(recruitment_sampling),
                feasibility_constraints: feasibility_constraints
                    .into_iter()
                    .map(Arc::from)
                    .collect::<Vec<_>>()
                    .into(),
                cost,
            });
        }
        let spec = ZTransportPlanSpec {
            max_evaluated: max_evaluated.unwrap_or_else(|| parsed.len().max(1)),
            candidates: parsed,
            identification_limits: self.limits.sid(),
        };
        let program = py
            .detach(move || compile_z_transport_evidence_plan(snapshot, spec, &ctx))
            .map_err(crate::py_err)?;
        Ok(PreparedZEvidencePlan {
            program,
            graph: self.graph.clone(),
            diagram: self.diagram.clone(),
            query: self.query.clone(),
            limits: self.limits,
        })
    }
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedZFailureSnapshot {
    program: CompiledZTransportFailureSnapshot,
    limits: StageLimits,
}

#[pymethods]
impl PreparedZFailureSnapshot {
    #[pyo3(signature=(*, cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Py<pyo3::types::PyBytes>> {
        let bytes = crate::detach_catch(py, || {
            let ctx = self.limits.context(cancel);
            let snapshot = self.program.execute(&ctx).map_err(z_plan_error)?;
            let wire = snapshot.to_wire().map_err(error)?;
            serde_json::to_vec(&wire).map_err(serialization_error)
        })?;
        Ok(py_bytes(py, &bytes))
    }
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedZEvidencePlan {
    program: CompiledZTransportEvidencePlan,
    graph: Admg,
    diagram: SelectionDiagram,
    query: ZTransportQuery,
    limits: StageLimits,
}

#[pymethods]
impl PreparedZEvidencePlan {
    #[pyo3(signature=(*, cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<(String, Vec<Py<ZTransportProposalStage>>)> {
        let plan = crate::detach_catch(py, || {
            let ctx = self.limits.context(cancel);
            self.program.execute(&ctx).map_err(z_plan_error)
        })?;
        let truncated = plan.truncated();
        let ids = |ids: Vec<Arc<str>>| ids.iter().map(ToString::to_string).collect::<Vec<_>>();
        let (ranked_sufficient, evaluated, unevaluated) =
            (ids(plan.ranked_sufficient), ids(plan.evaluated), ids(plan.unevaluated));
        let mut proposals = Vec::new();
        let mut assessments = Vec::new();
        for assessment in plan.assessments {
            let (outcome, reason) = match assessment.outcome {
                ZTransportCandidateOutcome::VerifiedSufficient(proposal) => {
                    proposals.push(Py::new(
                        py,
                        ZTransportProposalStage {
                            inner: proposal,
                            graph: self.graph.clone(),
                            diagram: self.diagram.clone(),
                            query: self.query.clone(),
                            limits: self.limits,
                        },
                    )?);
                    ("verified_sufficient", None)
                }
                ZTransportCandidateOutcome::Rejected { reason } => {
                    ("rejected", Some(reason.to_string()))
                }
            };
            assessments.push(
                serde_json::json!({"id":assessment.id.as_ref(),"cost":assessment.cost.amount,
                "sample_budget":assessment.cost.sample_budget,"outcome":outcome,"reason":reason}),
            );
        }
        let report = serde_json::json!({
            "assessments": assessments,
            "ranked_sufficient": ranked_sufficient,
            "candidate_universe_size": plan.candidate_universe_size,
            "search_limit": plan.search_limit,
            "evaluated": evaluated,
            "unevaluated": unevaluated,
            "truncated": truncated,
        })
        .to_string();
        Ok((report, proposals))
    }
}

#[pyclass(skip_from_py_object)]
#[derive(Clone)]
pub(crate) struct PreparedZTransportStage {
    /// The prepared formula compiled under the `ZTransportEstimate` route.
    inner: antecedent::analysis::kernel_programs::z_transport::CompiledZTransport,
    graph: Admg,
    diagram: SelectionDiagram,
    catalog: antecedent::query::EvidenceCatalog,
    last: Option<antecedent::ZTransportResult>,
    max_support_rows: usize,
    memory_bytes: Option<u64>,
    seed: u64,
}

#[pyclass(skip_from_py_object)]
struct ZTransportProposalStage {
    inner: antecedent::design::ZTransportProposal,
    graph: Admg,
    diagram: SelectionDiagram,
    query: ZTransportQuery,
    limits: StageLimits,
}

#[pymethods]
impl ZTransportProposalStage {
    /// Serialize the frozen failure, candidate delta, and checked derivation.
    fn export(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyBytes>> {
        let wire = self.inner.to_wire().map_err(error)?;
        let bytes = serde_json::to_vec(&wire).map_err(serialization_error)?;
        Ok(py_bytes(py, &bytes))
    }

    /// Recheck that the original snapshot and hypothetical proof still match.
    fn replay(&self, py: Python<'_>) -> PyResult<()> {
        crate::detach_catch(py, || self.inner.replay().map_err(error))
    }

    /// Receive matching study results, reidentify against the actual catalog, and prepare.
    #[pyo3(signature=(catalog, laws, assignments, provider_snapshot, *, empirical=false,
        max_operations=None, max_depth=None, max_support_rows=None, memory_bytes=None, seed=0, cancel=None))]
    #[allow(clippy::too_many_arguments)]
    #[allow(
        deprecated,
        reason = "the Python binding of the deprecated direct path; the Python function warns"
    )]
    fn receive(
        &self,
        py: Python<'_>,
        catalog: &Bound<'_, PyAny>,
        laws: &Bound<'_, PyAny>,
        assignments: BTreeMap<String, f64>,
        provider_snapshot: String,
        empirical: bool,
        max_operations: Option<crate::bridge::Limit<usize>>,
        max_depth: Option<crate::bridge::Limit<usize>>,
        max_support_rows: Option<crate::bridge::Limit<usize>>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PreparedZTransportStage> {
        let max_operations = crate::bridge::default_operations(max_operations);
        let max_depth = crate::bridge::default_depth(max_depth);
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let max_support_rows = max_support_rows.map(crate::bridge::Limit::get);
        let parsed_catalog = parse_catalog(catalog, &self.graph)?;
        let proposal_wire = self.inner.to_wire().map_err(error)?;
        let base_catalog = proposal_wire.snapshot.catalog.to_catalog().map_err(error)?;
        let catalog = align_catalog_regime_ids(&base_catalog, &parsed_catalog)?;
        let _arrival = self.inner.receive(&catalog, provider_snapshot).map_err(error)?;
        let max_support_rows = max_support_rows.unwrap_or(self.limits.max_support_rows);
        let memory_bytes = memory_bytes.or(self.limits.memory_bytes);
        let data = parse_laws(laws, &catalog, &self.graph, max_support_rows, RegimeCheck::Strict)?;
        if empirical {
            require_empirical_counts(&data)?;
        }
        let request = assignment_from_pairs(&self.graph.names, assignments)?;
        let diagram = self.diagram.clone();
        let query = self.query.clone();
        let named_graph = self.graph.clone();
        let sid = self.limits.sid();
        crate::detach_catch(py, move || {
            let ctx = execution_context(seed, memory_bytes, cancel);
            let proof =
                certified(identify_z_transport(&diagram, &query, sid, &ctx).map_err(error)?)?;
            let functional =
                bind_z_transport_catalog(&diagram, &query, &proof, &catalog).map_err(error)?;
            PreparedZTransportStage::build(
                diagram,
                functional,
                data,
                request,
                empirical,
                ExactEvaluationLimits { operations: max_operations, depth: max_depth },
                &ctx,
                named_graph,
                catalog,
                max_support_rows,
                memory_bytes,
                seed,
            )
        })
    }
}

impl PreparedZTransportStage {
    /// The one constructor behind prepare_exact, prepare_empirical and receive.
    #[allow(clippy::too_many_arguments)]
    fn build(
        diagram: SelectionDiagram,
        functional: antecedent::identify::BoundZTransportFunctional,
        data: antecedent::estimate::ExactTransportData,
        request: antecedent::estimate::Assignment,
        empirical: bool,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
        graph: Admg,
        catalog: antecedent::query::EvidenceCatalog,
        max_support_rows: usize,
        memory_bytes: Option<u64>,
        seed: u64,
    ) -> PyResult<Self> {
        let sensitivity_diagram = diagram.clone();
        let inner = if empirical {
            antecedent::Study::compile_z_transport_empirical(
                diagram, functional, data, request, limits, ctx,
            )
        } else {
            antecedent::Study::compile_z_transport(diagram, functional, data, request, limits, ctx)
        }
        .map_err(error)?;
        Ok(Self {
            inner,
            graph,
            diagram: sensitivity_diagram,
            catalog,
            last: None,
            max_support_rows,
            memory_bytes,
            seed,
        })
    }

    pub(crate) fn ctx(
        &self,
        memory_bytes: Option<u64>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> ExecutionContext {
        execution_context(self.seed, memory_bytes.or(self.memory_bytes), cancel)
    }

    fn last_result(&self, what: &str) -> PyResult<&antecedent::ZTransportResult> {
        self.last.as_ref().ok_or_else(|| {
            crate::refusal(
                antecedent::reason::reason_code!("not_executed"),
                format!("transport.no_execution_claim: {what}"),
            )
        })
    }

    /// The raw io-crate artifact of the last execution.
    pub(crate) fn raw_export(&self, what: &str) -> PyResult<Vec<u8>> {
        self.last_result(what)?
            .export_named(self.inner.prepared(), &self.graph.names)
            .map_err(error)
    }

    /// Interval JSON for one execution: availability is the presence of mean
    /// intervals, never a string test on the method name. `method` is the
    /// interval constructor and `reason` why it is withheld or uncalibrated.
    /// The retained prepared z stage (shared, immutable).
    pub(crate) fn prepared(&self) -> &antecedent::PreparedZTransport {
        self.inner.prepared()
    }

    fn interval_json(&self, result: &antecedent::ZTransportResult) -> serde_json::Value {
        let names = &self.graph.names;
        if result.mean_intervals().is_empty() {
            return serde_json::json!({"available": false, "reason": result.interval_reason()});
        }
        serde_json::json!({
            "available": true,
            "method": result.interval_method(),
            "reason": result.interval_reason(),
            "coverage_target": result.coverage_target(),
            "seed": self.seed,
            "mean_intervals": result.mean_intervals().iter().map(|(variable, lower, upper)| serde_json::json!({
                "outcome": &names[variable.as_usize()],
                "lower": lower,
                "upper": upper,
            })).collect::<Vec<_>>(),
        })
    }
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedMechanismSensitivity {
    program: CompiledZTransportMechanismSensitivity,
    seed: u64,
    memory_bytes: Option<u64>,
    baseline_digest: String,
    provider_snapshots: Vec<String>,
    decision_threshold: Option<f64>,
}

#[pymethods]
impl PreparedMechanismSensitivity {
    #[pyo3(signature=(*,memory_bytes=None,cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Py<PyAny>> {
        let ctx = execution_context(
            self.seed,
            memory_bytes.map(crate::bridge::Limit::get).or(self.memory_bytes),
            cancel,
        );
        let result =
            crate::detach_catch(py, || self.program.execute(&ctx).map_err(mechanism_refusal))?;
        let decision_threshold = self.decision_threshold;
        let baseline_digest = &self.baseline_digest;
        let provider_snapshots = &self.provider_snapshots;
        let value = serde_json::json!({
            "status":"available",
            "estimand": SENSITIVITY_ESTIMAND,
            "baseline":result.response.baseline,
            "assumption_range":{"minimum":result.response.minimum,"maximum":result.response.maximum},
            "interval_interpretation":result.response.interval_interpretation,
            "delta_domain":result.response.receipt.fraction_domain,
            "decision_threshold":decision_threshold,
            "tipping_fraction":result.response.tipping_fraction,
            "minimizing_outcome_by_stratum":result.response.receipt.minimizing_outcome_by_stratum,
            "maximizing_outcome_by_stratum":result.response.receipt.maximizing_outcome_by_stratum,
            "method":result.response.receipt.method,
            "baseline_binding":{"artifact_digest":baseline_digest,"query":result.query_binding,"source_regime":result.source_regime.raw(),"provider_snapshot":result.provider_snapshot,"provider_snapshots":provider_snapshots}
        });
        to_py_json(py, &value)
    }
}

#[pymethods]
impl PreparedZTransportStage {
    #[pyo3(signature=(seed=None))]
    fn fork(&self, py: Python<'_>, seed: Option<u64>) -> PyResult<Self> {
        crate::detach_catch(py, || {
            let mut branch = Self { seed: seed.unwrap_or(self.seed), last: None, ..self.clone() };
            let ctx = branch.ctx(None, None);
            branch.inner =
                self.inner.refresh(self.inner.prepared().data().clone(), &ctx).map_err(error)?;
            Ok(branch)
        })
    }

    /// Exact outcome-kernel contamination range for the registered surrogate formula.
    /// Other in-bound graphs refuse with `IncompatibleFormula`; call after `estimate`.
    #[pyo3(signature=(max_fraction, decision_threshold=None, *, memory_bytes=None, cancel=None))]
    fn mechanism_sensitivity(
        &self,
        py: Python<'_>,
        max_fraction: f64,
        decision_threshold: Option<f64>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Py<PyAny>> {
        let plan = self.prepare_mechanism_sensitivity(
            py,
            max_fraction,
            decision_threshold,
            memory_bytes,
            cancel.clone(),
        )?;
        plan.run(py, None, cancel)
    }

    #[pyo3(signature=(max_fraction, decision_threshold=None, *, memory_bytes=None, cancel=None))]
    fn prepare_mechanism_sensitivity(
        &self,
        py: Python<'_>,
        max_fraction: f64,
        decision_threshold: Option<f64>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PreparedMechanismSensitivity> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let baseline_bytes = self.raw_export("estimate before sensitivity analysis")?;
        let ctx = self.ctx(memory_bytes, cancel);
        let diagram = self.diagram.clone();
        let inner = self.inner.clone();
        let program = crate::detach_catch(py, move || {
            compile_mechanism_sensitivity(
                diagram,
                inner.prepared().functional().clone(),
                inner.prepared().data().clone(),
                max_fraction,
                decision_threshold,
                &ctx,
            )
        })?;
        let baseline_digest =
            antecedent::ZTransportSensitivityArtifactWire::baseline_digest(&baseline_bytes);
        let provider_snapshots = self
            .inner
            .prepared()
            .data()
            .laws()
            .iter()
            .map(|law| law.snapshot_identity().to_owned())
            .collect::<Vec<_>>();
        Ok(PreparedMechanismSensitivity {
            program,
            seed: self.seed,
            memory_bytes: memory_bytes.or(self.memory_bytes),
            baseline_digest,
            provider_snapshots,
            decision_threshold,
        })
    }

    /// Execute the frozen point formula. Cited empirical tables also publish a
    /// nominal interval; `seed` overrides the prepared seed for this execution.
    #[pyo3(signature=(estimator=None, posterior_draws=None, *, memory_bytes=None, cancel=None, seed=None))]
    fn estimate(
        &mut self,
        py: Python<'_>,
        estimator: Option<String>,
        posterior_draws: Option<u32>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
        seed: Option<u64>,
    ) -> PyResult<String> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let provider = match estimator.as_deref() {
            None => None,
            Some("empirical_support_bayesian_bootstrap") => {
                Some(antecedent::estimate::BayesianTransportLawProvider::EmpiricalSupport)
            }
            Some("state_space_dirichlet") => Some(
                antecedent::estimate::BayesianTransportLawProvider::DeclaredStateSpaceDirichlet,
            ),
            Some(name) => {
                return Err(crate::value_err(format!("unknown z-transport provider {name}")));
            }
        };
        if provider.is_none() && posterior_draws.is_some() {
            return Err(crate::value_err(
                "posterior_draws requires a Bayesian z-transport provider",
            ));
        }
        let next_seed = seed.unwrap_or(self.seed);
        let draws = posterior_draws.unwrap_or(199);
        let inner = self.inner.clone();
        let ctx = execution_context(next_seed, memory_bytes.or(self.memory_bytes), cancel);
        let result = crate::detach_catch(py, move || match provider {
            Some(provider) => inner.estimate_bayesian(provider, draws, &ctx).map_err(error),
            None => inner.estimate(&ctx).map_err(error),
        })?;
        let names = &self.graph.names;
        let query = self.inner.prepared().functional().derivation().query();
        let distribution = result.distribution();
        let payload = serde_json::json!({
            "status":"available",
            "scope":"single_source_z_transport_cited_joints_sound_incomplete",
            "seed": next_seed,
            "outcomes":query.outcomes.iter().map(|v| &names[v.as_usize()]).collect::<Vec<_>>(),
            "atoms":distribution.atoms.iter().map(|row| row.iter().map(Value::as_f64).collect::<Vec<_>>()).collect::<Vec<_>>(),
            "probabilities":distribution.probabilities.as_ref(),
            "factor_support":distribution.support.iter().map(|s| serde_json::json!({
                "expression":s.expression.raw(), "status":s.status, "denominator":s.denominator,
                "assignment":s.assignment.iter().map(|(v,x)| (names[v.as_usize()].as_str(), x.as_f64())).collect::<BTreeMap<_,_>>()
            })).collect::<Vec<_>>(),
            "interval": self.interval_json(&result)
        })
        .to_string();
        self.seed = next_seed;
        self.last = Some(result);
        Ok(payload)
    }

    /// Rebind fresh laws under the retained catalog and proof; the previous
    /// prepared state survives a failed rebind and the last claim is cleared.
    #[pyo3(signature=(laws, *, memory_bytes=None, cancel=None))]
    fn bind_snapshot(
        &self,
        py: Python<'_>,
        laws: &Bound<'_, PyAny>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Self> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let data = parse_laws(
            laws,
            &self.catalog,
            &self.graph,
            self.max_support_rows,
            RegimeCheck::Strict,
        )?;
        let inner = self.inner.clone();
        let ctx = self.ctx(memory_bytes, cancel);
        let inner = crate::detach_catch(py, move || inner.refresh(data, &ctx).map_err(error))?;
        Ok(Self { inner, last: None, ..self.clone() })
    }

    /// The last execution as a framed, independently consumable artifact.
    fn export(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyBytes>> {
        let raw = self.raw_export("estimate before exporting a z-transport artifact")?;
        let framed = frame_named_artifact(Z_TRANSPORT_PREFIX, &self.graph.names, raw)?;
        let container = crate::transport_common::export_framed(
            Z_TRANSPORT_PREFIX,
            &serde_json::Value::Null,
            &framed,
        )?;
        Ok(py_bytes(py, &container))
    }

    #[pyo3(signature=(max_fraction, decision_threshold=None, *, memory_bytes=None, cancel=None))]
    fn export_sensitivity(
        &self,
        py: Python<'_>,
        max_fraction: f64,
        decision_threshold: Option<f64>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Py<pyo3::types::PyBytes>> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let baseline = self.raw_export("estimate before exporting sensitivity artifact")?;
        let ctx = self.ctx(memory_bytes, cancel);
        let bytes = crate::detach_catch(py, move || {
            antecedent::ZTransportSensitivityArtifactWire::checked(
                baseline,
                max_fraction,
                decision_threshold,
                &ctx,
            )
            .map_err(error)?
            .export()
            .map_err(error)
        })?;
        Ok(py_bytes(py, &bytes))
    }

    /// The interval constructor, or the reason none was published.
    #[getter]
    fn interval_type(&self) -> &'static str {
        self.last.as_ref().map_or("no_interval_reported", |result| result.interval_type())
    }

    /// The interval constructor of the last execution, when one was published.
    #[getter]
    fn interval_method(&self) -> Option<&'static str> {
        self.last.as_ref().and_then(antecedent::ZTransportResult::interval_method)
    }

    /// Why the last execution's interval is withheld or uncalibrated.
    #[getter]
    fn interval_reason(&self) -> &'static str {
        self.last.as_ref().map_or("no_interval_reported", |result| result.interval_reason())
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.seed
    }
}

const SENSITIVITY_ESTIMAND: &str = "target active-minus-control mean outcome response";

/// Independently recheck a framed point artifact and recompute its point under
/// the consumer's limits; nothing the artifact stores raises them. The io
/// crate decides which artifact versions it accepts.
#[pyfunction]
#[pyo3(signature=(artifact, *, max_operations=None, max_depth=None, max_support_rows=None, max_laws=None, max_law_cells=None, memory_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments)]
fn consume_z_transport_artifact(
    py: Python<'_>,
    artifact: &[u8],
    max_operations: Option<crate::bridge::Limit<usize>>,
    max_depth: Option<crate::bridge::Limit<usize>>,
    max_support_rows: Option<crate::bridge::Limit<usize>>,
    max_laws: Option<crate::bridge::Limit<usize>>,
    max_law_cells: Option<crate::bridge::Limit<usize>>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<String> {
    let max_operations = crate::bridge::default_operations(max_operations);
    let max_depth = crate::bridge::default_depth(max_depth);
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let max_support_rows = max_support_rows.map(crate::bridge::Limit::get);
    let max_laws = max_laws.map(crate::bridge::Limit::get);
    let max_law_cells = max_law_cells.map(crate::bridge::Limit::get);
    let (names, bytes) =
        unframe_named_artifact_within(Z_TRANSPORT_PREFIX, artifact, "z-transport", memory_bytes)?;
    let limits =
        consume_limits(max_operations, max_depth, max_support_rows, max_laws, max_law_cells);
    crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_bytes, cancel);
        let consumed =
            ZTransportArtifactWire::consume_with_limits(&bytes, limits, &ctx).map_err(error)?;
        consumed.wire.check_variable_names(&names).map_err(error)?;
        crate::transport_exact_api::validate_artifact_names(
            &names,
            consumed.diagram.causal_graph(),
        )?;
        let distribution = &consumed.distribution;
        let name = |v: &VariableId| names[v.as_usize()].as_str();
        // The rechecked derivation travels with the artifact; report its rules so a
        // loaded result names the same theorem steps as the live one. A consumed
        // artifact is point-only: no interval is replayed.
        Ok(serde_json::json!({
            "status":"available",
            "scope":"single_source_z_transport_cited_joints_sound_incomplete",
            "proof": consumed.functional.derivation().to_record(),
            "premises_digest": consumed.wire.premises_digest,
            "at":consumed.request.entries().iter().map(|(v,x)|(name(v),x.as_f64())).collect::<BTreeMap<_,_>>(),
            "outcomes":distribution.outcomes.iter().map(name).collect::<Vec<_>>(),
            "atoms":distribution.atoms.iter().map(|a|a.iter().map(Value::as_f64).collect::<Vec<_>>()).collect::<Vec<_>>(),
            "probabilities":distribution.probabilities.to_vec(),
            "interval":{"available":false,"reason":"no_interval_reported"}
        }).to_string())
    })
}

/// The compiled `ZTransportMechanismSensitivity` program of the declared inputs.
fn compile_mechanism_sensitivity(
    diagram: SelectionDiagram,
    functional: antecedent::identify::BoundZTransportFunctional,
    data: antecedent::estimate::ExactTransportData,
    max_fraction: f64,
    decision_threshold: Option<f64>,
    ctx: &ExecutionContext,
) -> PyResult<CompiledZTransportMechanismSensitivity> {
    compile_z_transport_mechanism_sensitivity(
        diagram,
        functional,
        data,
        max_fraction,
        decision_threshold,
        ctx,
    )
    .map_err(error)
}

/// A compiled program's refusal as the direct kernel call raised it.
fn mechanism_refusal(
    failure: TerminalError<antecedent::validate::ZTransportSensitivityError>,
) -> PyErr {
    match failure {
        TerminalError::Kernel(failure) => error(failure),
        TerminalError::Refused(failure) => error(failure),
    }
}

/// Independently recheck a portable sensitivity artifact under the consumer's
/// limits. The typed result's query binding and provider snapshot are
/// recomputed from the embedded baseline, so the consumed dictionary carries
/// every field `estimate` does.
#[pyfunction]
#[pyo3(signature=(artifact, *, max_operations=None, max_depth=None, max_support_rows=None, max_laws=None, max_law_cells=None, memory_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments)]
fn consume_z_transport_sensitivity_artifact(
    py: Python<'_>,
    artifact: &[u8],
    max_operations: Option<crate::bridge::Limit<usize>>,
    max_depth: Option<crate::bridge::Limit<usize>>,
    max_support_rows: Option<crate::bridge::Limit<usize>>,
    max_laws: Option<crate::bridge::Limit<usize>>,
    max_law_cells: Option<crate::bridge::Limit<usize>>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Py<PyAny>> {
    let max_operations = crate::bridge::default_operations(max_operations);
    let max_depth = crate::bridge::default_depth(max_depth);
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let max_support_rows = max_support_rows.map(crate::bridge::Limit::get);
    let max_laws = max_laws.map(crate::bridge::Limit::get);
    let max_law_cells = max_law_cells.map(crate::bridge::Limit::get);
    let bytes = artifact.to_vec();
    let limits =
        consume_limits(max_operations, max_depth, max_support_rows, max_laws, max_law_cells);
    let (wire, typed) = crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_bytes, cancel);
        let wire = antecedent::ZTransportSensitivityArtifactWire::consume_with_limits(
            &bytes, limits, &ctx,
        )
        .map_err(error)?;
        let (diagram, functional, data, _request, _limits, _point) =
            ZTransportArtifactWire::reconstruct(&wire.baseline_artifact, limits, &ctx)
                .map_err(error)?;
        let typed = compile_mechanism_sensitivity(
            diagram,
            functional,
            data,
            wire.max_fraction,
            wire.decision_threshold,
            &ctx,
        )?
        .execute(&ctx)
        .map_err(mechanism_refusal)?;
        Ok((wire, typed))
    })?;
    let value = serde_json::json!({
        "status":"available",
        "estimand": SENSITIVITY_ESTIMAND,
        "baseline":wire.baseline,
        "assumption_range":{"minimum":wire.assumption_range[0],"maximum":wire.assumption_range[1]},
        "delta_domain":[0.0,wire.max_fraction],
        "decision_threshold":wire.decision_threshold,
        "tipping_fraction":wire.tipping_fraction,
        "minimizing_outcome_by_stratum":wire.minimizing_outcome_by_stratum,
        "maximizing_outcome_by_stratum":wire.maximizing_outcome_by_stratum,
        "interval_interpretation":wire.interval_interpretation,
        "method":wire.method,
        "baseline_binding":{
            "artifact_digest":wire.baseline_artifact_digest,
            "premises_digest":wire.baseline_premises_digest,
            "query":typed.query_binding,
            "source_regime":wire.source_regime,
            "provider_snapshot":typed.provider_snapshot,
            "provider_snapshots":wire.provider_snapshots
        }
    });
    to_py_json(py, &value)
}

/// Independently replay a portable proposal: the frozen failure is re-derived
/// under the caller's identification limits and the hypothetical proof rebound.
#[pyfunction]
#[pyo3(signature=(artifact, *, max_steps=None, max_depth=None, memory_bytes=None, cancel=None))]
fn replay_z_transport_proposal(
    py: Python<'_>,
    artifact: &[u8],
    max_steps: Option<crate::bridge::Limit<usize>>,
    max_depth: Option<crate::bridge::Limit<usize>>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<()> {
    let max_depth = crate::bridge::default_depth(max_depth);
    let max_steps = crate::bridge::default_steps(max_steps);
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let wire: antecedent::design::ZTransportProposalWire =
        crate::bridge::from_slice_bounded(crate::bridge::admit_bytes(artifact)?)
            .map_err(serialization_error)?;
    crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_bytes, cancel);
        wire.replay(SidLimits { steps: max_steps, depth: max_depth }, &ctx).map_err(error)?;
        Ok(())
    })
}

/// Recheck a portable failure snapshot: the status is re-derived from the
/// embedded graph, query and catalog under the caller's identification
/// limits, so an edited status never survives.
#[pyfunction]
#[pyo3(signature=(artifact, *, max_steps=None, max_depth=None, memory_bytes=None, cancel=None))]
fn consume_z_transport_failure_snapshot(
    py: Python<'_>,
    artifact: &[u8],
    max_steps: Option<crate::bridge::Limit<usize>>,
    max_depth: Option<crate::bridge::Limit<usize>>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Py<PyAny>> {
    let max_depth = crate::bridge::default_depth(max_depth);
    let max_steps = crate::bridge::default_steps(max_steps);
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let wire: ZTransportFailureSnapshotWire =
        crate::bridge::from_slice_bounded(crate::bridge::admit_bytes(artifact)?)
            .map_err(serialization_error)?;
    let checked = wire.clone();
    crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_bytes, cancel);
        ZTransportFailureSnapshot::from_wire(
            &checked,
            SidLimits { steps: max_steps, depth: max_depth },
            &ctx,
        )
        .map_err(error)?;
        Ok(())
    })?;
    let value = serde_json::json!({
        "version": wire.version,
        "status": serde_json::to_value(&wire.status).map_err(serialization_error)?,
        "obligations": wire.obligations,
        "z_obstruction": wire.z_obstruction,
    });
    to_py_json(py, &value)
}

#[pyfunction]
#[pyo3(signature=(graph, selections, source, target, outcomes, treatments, controllable, experiment_assignment, *, max_steps=None, max_depth=None, max_support_rows=None, memory_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments)]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn identify_z_transport_stage(
    py: Python<'_>,
    graph: PyRef<'_, Admg>,
    selections: Vec<String>,
    source: String,
    target: String,
    outcomes: Vec<String>,
    treatments: Vec<String>,
    controllable: Vec<String>,
    experiment_assignment: BTreeMap<String, f64>,
    max_steps: Option<crate::bridge::Limit<usize>>,
    max_depth: Option<crate::bridge::Limit<usize>>,
    max_support_rows: Option<crate::bridge::Limit<usize>>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<ZTransportStage> {
    let max_depth = crate::bridge::default_depth(max_depth);
    let max_steps = crate::bridge::default_steps(max_steps);
    let max_support_rows = crate::bridge::default_support_rows(max_support_rows);
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let coordinates = |variables: Vec<String>| -> PyResult<Arc<[VariableId]>> {
        variables
            .iter()
            .map(|name| resolve(&graph.names, name))
            .collect::<PyResult<Vec<_>>>()
            .map(Arc::from)
    };
    let query = ZTransportQuery {
        outcomes: coordinates(outcomes)?,
        treatments: coordinates(treatments)?,
        controllable: coordinates(controllable)?,
        experiment_assignment: intervention_assignments(&graph.names, experiment_assignment)?,
        source: source.into(),
        target: target.into(),
    };
    let diagram =
        SelectionDiagram::try_new(graph.aligned_to_names(&graph.names)?, coordinates(selections)?)
            .map_err(error)?;
    let named_graph = Admg { admg: graph.admg.clone(), names: graph.names.clone() };
    let limits = StageLimits { max_steps, max_depth, max_support_rows, memory_bytes };
    // The bounded search runs under the stage's limits; the same limits are
    // retained for every catalog decision, snapshot, preparation and proposal
    // made from this stage.
    let result = crate::detach_catch(py, move || {
        let ctx = limits.context(cancel);
        identify_z_transport(&diagram, &query, limits.sid(), &ctx)
            .map(|result| (result, diagram, query))
            .map_err(error)
    })?;
    let (result, diagram, query) = result;
    Ok(ZTransportStage { result, graph: named_graph, diagram, query, limits })
}

pub(crate) fn intervention_assignments(
    names: &[String],
    assignment: BTreeMap<String, f64>,
) -> PyResult<Arc<[antecedent::query::InterventionAssignment]>> {
    assignment
        .into_iter()
        .map(|(name, value)| {
            Ok(antecedent::query::InterventionAssignment {
                variable: resolve(names, &name)?,
                value: Value::f64(value),
            })
        })
        .collect::<PyResult<Vec<_>>>()
        .map(Arc::from)
}

/// Search two restricted sources separately on one shared graph. Also accepts
/// the bounded case of two disconnected static outcome components, where each
/// source supplies one checked component factor.
///
/// `sources` are `(population, controllable, experiment_assignment, selections)`
/// in the order of `catalogs`. The result names a single identifying source,
/// two checked component proofs, both line-11 obstructions, or a typed refusal.
#[pyfunction]
#[pyo3(signature=(graph, target, outcomes, treatments, sources, catalogs, *, max_steps=None, max_depth=None, memory_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn decide_two_source_z_transport_stage(
    py: Python<'_>,
    graph: PyRef<'_, Admg>,
    target: String,
    outcomes: Vec<String>,
    treatments: Vec<String>,
    sources: Vec<(String, Vec<String>, BTreeMap<String, f64>, Vec<String>)>,
    catalogs: Vec<Bound<'_, PyAny>>,
    max_steps: Option<crate::bridge::Limit<usize>>,
    max_depth: Option<crate::bridge::Limit<usize>>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Py<PyAny>> {
    let max_depth = crate::bridge::default_depth(max_depth);
    let max_steps = crate::bridge::default_steps(max_steps);
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    if sources.len() != 2 || catalogs.len() != 2 {
        return Err(crate::value_err(
            "two-source z-transport takes exactly two sources and two catalogs",
        ));
    }
    let coordinates = |variables: &[String]| -> PyResult<Arc<[VariableId]>> {
        variables
            .iter()
            .map(|name| resolve(&graph.names, name))
            .collect::<PyResult<Vec<_>>>()
            .map(Arc::from)
    };
    let named = Admg { admg: graph.admg.clone(), names: graph.names.clone() };
    let mut specs = Vec::with_capacity(2);
    for (population, controllable, assignment, selections) in sources {
        specs.push(ZTransportSourceSpec {
            population: population.into(),
            controllable: coordinates(&controllable)?,
            experiment_assignment: intervention_assignments(&graph.names, assignment)?,
            selection_targets: coordinates(&selections)?,
        });
    }
    let parsed = catalogs
        .iter()
        .map(|catalog| parse_catalog(catalog, &named))
        .collect::<PyResult<Vec<_>>>()?;
    let query = TwoSourceZTransportQuery {
        outcomes: coordinates(&outcomes)?,
        treatments: coordinates(&treatments)?,
        target: target.into(),
        sources: [specs[0].clone(), specs[1].clone()],
    };
    let shared = graph.aligned_to_names(&graph.names)?;
    let value = crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_bytes, cancel);
        let decision = decide_two_source_z_transport(
            &shared,
            &query,
            [&parsed[0], &parsed[1]],
            SidLimits { steps: max_steps, depth: max_depth },
            &ctx,
        )
        .map_err(error)?;
        let status = decision.identification_status().as_str();
        let mut value = match decision {
            TwoSourceZTransportDecision::Identified { source, derivation } => {
                let index = usize::from(query.sources[1].population == source);
                serde_json::json!({
                    "outcome": "identified",
                    "source": source.as_ref(),
                    "proof": derivation.to_record(),
                    "inspection": derivation.inspect_proof(&parsed[index]),
                })
            }
            TwoSourceZTransportDecision::CombinedIdentified { components, factorization } => {
                let combination = match factorization {
                    ComponentFactorization::DisconnectedGraphComponents => {
                        "independent_disconnected_components"
                    }
                    ComponentFactorization::InterventionSeparatedGroups => {
                        "intervention_separated_groups"
                    }
                };
                serde_json::json!({
                    "outcome": "combined_identified",
                    "components": components.iter().map(|component| {
                        let source_index = usize::from(query.sources[1].population == component.source);
                        serde_json::json!({
                            "source": component.source.as_ref(),
                            "outcomes": component.outcomes.iter().map(|v| v.raw()).collect::<Vec<_>>(),
                            "treatments": component.treatments.iter().map(|v| v.raw()).collect::<Vec<_>>(),
                            "proof": component.derivation.to_record(),
                            "inspection": component.derivation.inspect_proof(&parsed[source_index]),
                        })
                    }).collect::<Vec<_>>(),
                    "combination": combination,
                })
            }
            TwoSourceZTransportDecision::ProvenNonTransportable { obstructions } => {
                serde_json::json!({
                    "outcome": "proven_non_transportable",
                    "obstructions": obstructions.iter().map(ZTransportObstruction::to_record).collect::<Vec<_>>(),
                    "sources": query.sources.iter().map(|s| s.population.as_ref()).collect::<Vec<_>>(),
                })
            }
            TwoSourceZTransportDecision::NotCertified { reason } => serde_json::json!({
                "outcome": "not_certified",
                "reason": reason,
            }),
        };
        value["identification_status"] = status.into();
        Ok(value)
    })?;
    to_py_json(py, &value)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedMechanismSensitivity>()?;
    module.add_class::<ZTransportStage>()?;
    module.add_class::<PreparedZFailureSnapshot>()?;
    module.add_class::<PreparedZEvidencePlan>()?;
    module.add_class::<PreparedZTransportStage>()?;
    module.add_class::<ZTransportProposalStage>()?;
    module.add_function(wrap_pyfunction!(identify_z_transport_stage, module)?)?;
    module.add_function(wrap_pyfunction!(decide_two_source_z_transport_stage, module)?)?;
    module.add_function(wrap_pyfunction!(consume_z_transport_artifact, module)?)?;
    module.add_function(wrap_pyfunction!(consume_z_transport_sensitivity_artifact, module)?)?;
    module.add_function(wrap_pyfunction!(consume_z_transport_failure_snapshot, module)?)?;
    module.add_function(wrap_pyfunction!(replay_z_transport_proposal, module)?)?;
    Ok(())
}

/// The Python exception of a refused z-transport snapshot or plan: the planner's own mapping,
/// or the compiler's refusal.
fn z_plan_error(failure: TerminalError<ZTransportPlanningError>) -> PyErr {
    match failure {
        TerminalError::Kernel(failure) => error(failure),
        TerminalError::Refused(failure) => crate::py_err(failure),
    }
}
