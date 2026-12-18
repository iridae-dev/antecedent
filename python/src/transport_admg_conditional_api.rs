//! Python bindings for ADMG conditional transport.
use crate::transport_common::{
    RegimeCheck, assignment_from_pairs, error, execution_context, frame_named_artifact, parse_laws,
    resolve, serialization_error, unframe_named_artifact, unframe_named_artifact_within,
};
use crate::transport_z_api::to_py_json;
use crate::{graphs::Admg, transport_interference_api::parse_catalog};
use antecedent::estimate::{Assignment, ExactEvaluationLimits};
use antecedent::execution::{SearchLimits, SearchReceipt};
use antecedent::graph::SelectionDiagram;
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
use antecedent::identify::{
    ClassicalTransportQuery, ConditionalObstructionCandidate, ConditionalTransportDecision,
    ConditionalTransportQuery, ConditionalWitnessRecord, IdentificationError,
    admg_conditional_refusal, decide_admg_conditional_transport,
};
use antecedent::io::IoError;
use antecedent::io::admg_conditional_transport_artifact::{
    AdmgConditionalArtifactWire, AdmgConditionalConsumeLimits, AdmgConditionalObstructionWire,
};
use antecedent::prelude::{Value, VariableId};
use antecedent::query::EvidenceCatalog;
use pyo3::prelude::*;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Magic prefix of a portable conditional artifact: the io crate's versioned
/// CBOR wire, framed with the variable names it was built under.
const PREFIX: &[u8] = b"ANTECEDENT-ADMG-CONDITIONAL\x01";
/// Magic prefix of a portable proven obstruction, framed the same way.
const OBSTRUCTION_PREFIX: &[u8] = b"ANTECEDENT-ADMG-CONDITIONAL-OBSTRUCTION\x01";

/// Sound, incomplete conditional transport over the classical complete-source family.
const SCOPE: &str = "admg_conditional_transport_sound_incomplete";

fn names_of(names: &[String], variables: &[VariableId]) -> Vec<String> {
    variables
        .iter()
        .map(|v| names.get(v.as_usize()).cloned().unwrap_or_else(|| format!("v{}", v.raw())))
        .collect()
}

fn receipt_json(receipt: &SearchReceipt) -> serde_json::Value {
    serde_json::json!({
        "stop": receipt.stop.code(),
        "operations_limit": receipt.operations_limit,
        "depth_limit": receipt.depth_limit,
        "memory_limit_bytes": receipt.memory_limit_bytes,
        "operations_consumed": receipt.operations_consumed,
        "depth_reached": receipt.depth_reached,
        "explored": receipt.explored,
        "unevaluated": receipt.unevaluated,
    })
}

/// The reduced joint's s-hedge in variable names; `proof` says whether a
/// verified witness accompanies it.
fn candidate_json(
    candidate: &ConditionalObstructionCandidate,
    names: &[String],
    proof: bool,
) -> serde_json::Value {
    let record = candidate.s_hedge().to_record();
    let pair = |(a, b): &(u32, u32)| {
        [names_of(names, &[VariableId::from_raw(*a)]), names_of(names, &[VariableId::from_raw(*b)])]
            .concat()
    };
    let forest = |forest: &antecedent::identify::SelectionForestRecord| {
        serde_json::json!({
            "nodes": names_of(names, &forest.nodes.iter().copied().map(VariableId::from_raw).collect::<Vec<_>>()),
            "directed": forest.directed.iter().map(pair).collect::<Vec<_>>(),
            "bidirected": forest.bidirected.iter().map(pair).collect::<Vec<_>>(),
        })
    };
    let reduced = candidate.reduced_query();
    serde_json::json!({
        "reduced_query": {
            "outcomes": names_of(names, &reduced.outcomes),
            "treatments": names_of(names, &reduced.treatments),
        },
        "larger": forest(&record.larger),
        "smaller": forest(&record.smaller),
        "proof": proof,
    })
}

/// A verified two-model witness in variable names; probabilities are exact
/// rationals `"p/q"`.
fn witness_json(witness: &ConditionalWitnessRecord, names: &[String]) -> serde_json::Value {
    let name = |v: u32| names_of(names, &[VariableId::from_raw(v)]).remove(0);
    let edge = |e: &[u32; 2]| [name(e[0]), name(e[1])];
    let kernel = |k: &antecedent::identify::WitnessKernelRecord| {
        serde_json::json!({
            "node": name(k.node),
            "parents": k.parents.iter().map(|p| name(*p)).collect::<Vec<_>>(),
            "latents": k.latents.iter().map(edge).collect::<Vec<_>>(),
            "p_one": k.ones,
        })
    };
    let model = |m: &antecedent::identify::WitnessModelRecord| {
        serde_json::json!({
            "latents": m.latents.iter().map(|l| serde_json::json!({"edge": edge(&l.edge), "probabilities": l.probabilities})).collect::<Vec<_>>(),
            "source": m.source.iter().map(kernel).collect::<Vec<_>>(),
            "target": m.target.iter().map(kernel).collect::<Vec<_>>(),
        })
    };
    serde_json::json!({
        "first_model": model(&witness.first),
        "second_model": model(&witness.second),
        "treatment_level": witness.treatment_level,
        "conditioned_level": witness.conditioned_level,
        "outcome_level": witness.outcome_level,
        "first_value": witness.first_value,
        "second_value": witness.second_value,
        "verified": true,
    })
}

/// The decision in variable names.
fn decision_json(
    decision: &ConditionalTransportDecision,
    names: &[String],
) -> PyResult<serde_json::Value> {
    let reduced = |q: &ClassicalTransportQuery| {
        serde_json::json!({
            "outcomes": names_of(names, &q.outcomes),
            "treatments": names_of(names, &q.treatments),
        })
    };
    let mut payload = match decision {
        ConditionalTransportDecision::Identified(bound) => {
            let derivation = bound.derivation();
            serde_json::json!({
                "outcome": "identified",
                "moved": names_of(names, derivation.moves()),
                "remaining": names_of(names, derivation.remaining()),
                "reduced_query": reduced(derivation.reduced_query()),
                "rules": derivation.joint().rules(),
                "cited_leaves": bound
                    .cited_leaves()
                    .into_iter()
                    .map(|(population, regime)| serde_json::json!({"population": population.as_ref(), "regime": regime}))
                    .collect::<Vec<_>>(),
            })
        }
        ConditionalTransportDecision::MissingEvidence { derivation, obligations } => {
            serde_json::json!({
                "outcome": "missing_evidence",
                "moved": names_of(names, derivation.moves()),
                "remaining": names_of(names, derivation.remaining()),
                "reduced_query": reduced(derivation.reduced_query()),
                "obligations": obligations
                    .iter()
                    .map(|o| crate::transport_common::resolve_variable_ids(o, names))
                    .collect::<Vec<_>>(),
            })
        }
        ConditionalTransportDecision::ProvenNonTransportable(proof) => serde_json::json!({
            "outcome": "proven_non_transportable",
            "moved": names_of(names, proof.moves()),
            "remaining": names_of(names, proof.remaining()),
            // The reduced joint's s-hedge explains the obstruction; the proof is
            // the exactly verified two-model witness.
            "candidate": proof.candidate().map(|candidate| candidate_json(candidate, names, true)),
            "witness": witness_json(proof.witness(), names),
            "record": serde_json::to_value(proof.to_record())
                .map_err(|error| crate::serialization_err(error.to_string()))?,
        }),
        ConditionalTransportDecision::NotCertified(inspection) => serde_json::json!({
            "outcome": "not_certified",
            "moved": names_of(names, &inspection.moves),
            "remaining": names_of(names, &inspection.remaining),
            "stages": inspection
                .stages
                .iter()
                .map(|s| serde_json::json!({"stage": s.stage, "outcome": s.outcome}))
                .collect::<Vec<_>>(),
            // Inspection only: the reduced joint's verified s-hedge, without a
            // verified two-model witness, is no impossibility claim.
            "candidate": inspection
                .candidate
                .as_ref()
                .map(|candidate| candidate_json(candidate, names, false)),
        }),
        ConditionalTransportDecision::Exhausted(receipt) => serde_json::json!({
            "outcome": "exhausted",
            "receipt": receipt_json(receipt),
        }),
    };
    payload["reason_code"] = decision.reason_code().into();
    payload["detail"] = decision.detail_code().into();
    Ok(payload)
}

fn point_json(
    distribution: &antecedent::estimate::ExactDistribution,
    names: &[String],
) -> serde_json::Value {
    serde_json::json!({
        "outcomes": names_of(names, &distribution.outcomes),
        "atoms": distribution.atoms.iter().map(|row| row.iter().map(Value::as_f64).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "probabilities": distribution.probabilities.as_ref(),
    })
}

/// Every request's conditional point and outcome means; request 0 at the top level.
fn points_json(
    requests: &[Assignment],
    distributions: &[antecedent::estimate::ExactDistribution],
    names: &[String],
) -> serde_json::Value {
    let mut payload = point_json(&distributions[0], names);
    payload["requests"] = requests
        .iter()
        .zip(distributions)
        .map(|(request, distribution)| {
            let mut entry = point_json(distribution, names);
            entry["assignment"] = request
                .entries()
                .iter()
                .map(|(v, x)| (names[v.as_usize()].clone(), serde_json::json!(x.as_f64())))
                .collect::<serde_json::Map<_, _>>()
                .into();
            entry["means"] = distribution
                .outcomes
                .iter()
                .map(|v| {
                    (names[v.as_usize()].clone(), serde_json::json!(distribution.mean(*v).ok()))
                })
                .collect::<serde_json::Map<_, _>>()
                .into();
            entry
        })
        .collect::<Vec<_>>()
        .into();
    payload["interval"] = serde_json::json!({"available": false, "status": "point_only"});
    payload["status"] = "available".into();
    payload["scope"] = SCOPE.into();
    payload
}

/// One request mapping, or a sequence of them.
fn parse_requests(names: &[String], assignments: &Bound<'_, PyAny>) -> PyResult<Vec<Assignment>> {
    if let Ok(single) = assignments.extract::<BTreeMap<String, f64>>() {
        return Ok(vec![assignment_from_pairs(names, single)?]);
    }
    let many = assignments.extract::<Vec<BTreeMap<String, f64>>>().map_err(|_| {
        crate::value_err(
            "assignments must be a mapping of variable names to levels, or a sequence of them",
        )
    })?;
    if many.is_empty() {
        return Err(crate::value_err("assignments must name at least one request"));
    }
    many.into_iter().map(|pairs| assignment_from_pairs(names, pairs)).collect()
}

/// An identification error of this route as its `(reason code, detail)` refusal.
fn identification_error(e: IdentificationError) -> PyErr {
    match admg_conditional_refusal(&e) {
        Some((code, detail)) => {
            let text = e.to_string();
            crate::refusal(
                code,
                if text.starts_with(detail) { text } else { format!("{detail}: {text}") },
            )
        }
        None => error(e),
    }
}

/// An io error: a typed artifact refusal keeps its `(reason code, detail)` pair.
fn io_error(e: IoError) -> PyErr {
    match e {
        IoError::AdmgConditional(inner) => {
            let (code, detail) = inner.refusal();
            let text = inner.to_string();
            crate::refusal(
                code,
                if text.starts_with(detail) { text } else { format!("{detail}: {text}") },
            )
        }
        other => error(other),
    }
}

/// A bounded conditional transport decision against one catalog.
#[pyclass(skip_from_py_object)]
struct AdmgConditionalTransportStage {
    decision: ConditionalTransportDecision,
    graph: Admg,
    diagram: SelectionDiagram,
    catalog: EvidenceCatalog,
    search: SearchLimits,
    max_support_rows: usize,
    memory_bytes: Option<u64>,
}

#[pymethods]
impl AdmgConditionalTransportStage {
    /// Identification status in the shared transport vocabulary: `identified`,
    /// `proven_non_transportable`, `missing_evidence`, `not_certified` or
    /// `budget_cancel`. `outcome` keeps its earlier spelling.
    #[getter]
    fn identification_status(&self) -> &'static str {
        self.decision.identification_status().as_str()
    }
    /// Legacy spelling (deprecated; read `identification_status`): `identified`,
    /// `proven_non_transportable`, `missing_evidence`, `not_certified` or
    /// `exhausted`.
    #[getter]
    #[doc(hidden)]
    fn outcome(&self) -> &'static str {
        match &self.decision {
            ConditionalTransportDecision::Identified(_) => "identified",
            ConditionalTransportDecision::ProvenNonTransportable(_) => "proven_non_transportable",
            ConditionalTransportDecision::MissingEvidence { .. } => "missing_evidence",
            ConditionalTransportDecision::NotCertified(_) => "not_certified",
            ConditionalTransportDecision::Exhausted(_) => "exhausted",
        }
    }

    /// The decision in variable names.
    #[doc(hidden)]
    fn decision(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut value = decision_json(&self.decision, &self.graph.names)?;
        value["identification_status"] = self.decision.identification_status().as_str().into();
        to_py_json(py, &value)
    }

    /// Prepare exact-law evaluation for one request mapping (binding the
    /// treatments and conditioned variables), or a sequence of them.
    #[pyo3(signature=(laws, assignments, *, max_operations=None, max_depth=None, seed=0, cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_exact(
        &self,
        py: Python<'_>,
        laws: &Bound<'_, PyAny>,
        assignments: &Bound<'_, PyAny>,
        max_operations: Option<crate::bridge::Limit<usize>>,
        max_depth: Option<crate::bridge::Limit<usize>>,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PreparedAdmgConditionalTransportStage> {
        let max_operations = crate::bridge::default_operations(max_operations);
        let max_depth = crate::bridge::default_depth(max_depth);
        let ConditionalTransportDecision::Identified(bound) = &self.decision else {
            let code = self
                .decision
                .reason_code()
                .unwrap_or(antecedent::reason::reason_code!("transport_not_certified"));
            let detail = self.decision.detail_code().unwrap_or_default();
            return Err(crate::refusal(
                code,
                format!("{detail}: only an identified decision can be prepared; see decision()"),
            ));
        };
        let data = parse_laws(
            laws,
            &self.catalog,
            &self.graph,
            self.max_support_rows,
            RegimeCheck::Strict,
        )?;
        let requests = parse_requests(&self.graph.names, assignments)?;
        let (diagram, functional, search, memory_bytes) =
            (self.diagram.clone(), bound.as_ref().clone(), self.search, self.memory_bytes);
        let inner = crate::detach_catch(py, move || {
            let ctx = execution_context(seed, memory_bytes, cancel);
            let limits = ExactEvaluationLimits { operations: max_operations, depth: max_depth };
            antecedent::StudyBuilder::admg_conditional_transport(
                diagram, functional, search, data, requests, limits, &ctx,
            )
            .map_err(io_error)
        })?;
        Ok(PreparedAdmgConditionalTransportStage {
            inner,
            graph: self.graph.clone(),
            catalog: self.catalog.clone(),
            last: None,
            max_support_rows: self.max_support_rows,
            memory_bytes: self.memory_bytes,
            seed,
        })
    }

    /// A proven obstruction as a framed artifact: the proof record with its
    /// two-model witness, re-verified by
    /// `consume_admg_conditional_obstruction_artifact`. Any other outcome refuses
    /// with its own reason code.
    fn export_obstruction(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyBytes>> {
        let ConditionalTransportDecision::ProvenNonTransportable(proof) = &self.decision else {
            let code = self
                .decision
                .reason_code()
                .unwrap_or(antecedent::reason::reason_code!("transport_not_certified"));
            let detail = self.decision.detail_code().unwrap_or_default();
            return Err(crate::refusal(
                code,
                format!("{detail}: only a proven obstruction exports as an obstruction artifact"),
            ));
        };
        let (diagram, proof, names) =
            (self.diagram.clone(), proof.as_ref().clone(), self.graph.names.clone());
        let raw = crate::detach_catch(py, move || {
            let ctx = execution_context(0, None, None);
            antecedent::analysis::api::export_admg_conditional_obstruction(
                &diagram, &proof, &names, &ctx,
            )
            .map_err(io_error)
        })?;
        let framed = frame_named_artifact(OBSTRUCTION_PREFIX, &self.graph.names, raw)?;
        // An obstruction states no identity of its own for the container to carry.
        let container = crate::transport_common::export_framed(
            OBSTRUCTION_PREFIX,
            &serde_json::Value::Null,
            &framed,
        )?;
        Ok(pyo3::types::PyBytes::new(py, &container).unbind())
    }

    /// Prepare with counted laws. The route publishes exact-law points only (no sampling
    /// theory exists for it), so preparation passes through the support gate.
    #[pyo3(signature=(laws, assignments, *, max_operations=None, max_depth=None, seed=0, cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_empirical(
        &self,
        py: Python<'_>,
        laws: &Bound<'_, PyAny>,
        assignments: &Bound<'_, PyAny>,
        max_operations: Option<crate::bridge::Limit<usize>>,
        max_depth: Option<crate::bridge::Limit<usize>>,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PreparedAdmgConditionalTransportStage> {
        antecedent::execution::support_gate::require_supported_unscoped(
            antecedent::reason::reason_details::admg_transport::COUNTED_LAWS_UNSUPPORTED,
            &["admg_conditional.counted_law_plugin_check"],
        )
        .map_err(|e| crate::not_supported_err(&e))?;
        self.prepare_exact(py, laws, assignments, max_operations, max_depth, seed, cancel)
    }
}

/// A prepared conditional formula; estimation evaluates the frozen plans.
#[pyclass(skip_from_py_object)]
#[derive(Clone)]
struct PreparedAdmgConditionalTransportStage {
    inner: antecedent::PreparedAdmgConditionalTransport,
    graph: Admg,
    catalog: EvidenceCatalog,
    last: Option<antecedent::AdmgConditionalResult>,
    max_support_rows: usize,
    memory_bytes: Option<u64>,
    seed: u64,
}

#[pymethods]
impl PreparedAdmgConditionalTransportStage {
    #[pyo3(signature=(seed=None))]
    fn fork(&self, seed: Option<u64>) -> PyResult<Self> {
        let mut branch = Self { seed: seed.unwrap_or(self.seed), last: None, ..self.clone() };
        let ctx = execution_context(branch.seed, branch.memory_bytes, None);
        branch.inner = self.inner.requote_execution(&ctx).map_err(io_error)?;
        Ok(branch)
    }

    /// Evaluate every prepared request. Exact laws are point-only:
    /// `interval["available"]` is always false.
    #[pyo3(signature=(*, memory_bytes=None, cancel=None, seed=None))]
    fn estimate(
        &mut self,
        py: Python<'_>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
        seed: Option<u64>,
    ) -> PyResult<String> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let next_seed = seed.unwrap_or(self.seed);
        let ctx = execution_context(next_seed, memory_bytes.or(self.memory_bytes), cancel);
        let inner = self.inner.clone();
        let result = crate::detach_catch(py, move || inner.estimate(&ctx).map_err(io_error))?;
        let mut payload =
            points_json(self.inner.requests(), result.distributions(), &self.graph.names);
        payload["seed"] = next_seed.into();
        self.seed = next_seed;
        self.last = Some(result);
        Ok(payload.to_string())
    }

    /// Replace laws for the snapshots the frozen catalog binds; the proof is
    /// unchanged and the last result is cleared.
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
        let ctx = execution_context(self.seed, memory_bytes.or(self.memory_bytes), cancel);
        let inner = self.inner.clone();
        let inner = crate::detach_catch(py, move || inner.refresh(data, &ctx).map_err(io_error))?;
        Ok(Self { inner, last: None, ..self.clone() })
    }

    /// The last execution as a framed artifact a consumer re-derives and replays.
    fn export(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyBytes>> {
        let result = self.last.as_ref().ok_or_else(|| {
            crate::refusal(
                antecedent::reason::reason_code!("not_executed"),
                "transport.no_execution_claim: estimate before exporting a conditional transport artifact",
            )
        })?;
        let raw = result.export_named(&self.inner, &self.graph.names).map_err(io_error)?;
        let framed = frame_named_artifact(PREFIX, &self.graph.names, raw)?;
        let container =
            crate::transport_common::export_framed(PREFIX, &serde_json::Value::Null, &framed)?;
        Ok(pyo3::types::PyBytes::new(py, &container).unbind())
    }

    /// The retained plan: moves, remaining set, reduced query and request count.
    #[doc(hidden)]
    fn plan(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let names = &self.graph.names;
        let derivation = self.inner.functional().derivation();
        to_py_json(
            py,
            &serde_json::json!({
                "moved": names_of(names, derivation.moves()),
                "remaining": names_of(names, derivation.remaining()),
                "reduced_outcomes": names_of(names, &derivation.reduced_query().outcomes),
                "reduced_treatments": names_of(names, &derivation.reduced_query().treatments),
                "compiled_plans": self.inner.plans().len(),
            }),
        )
    }

    #[getter]
    #[doc(hidden)]
    fn seed(&self) -> u64 {
        self.seed
    }
}

/// Decide a bounded ADMG conditional transport query `P*(outcomes | do(treatments),
/// conditioned_on)` against a catalog, once; every preparation reuses it.
#[pyfunction]
#[doc(hidden)]
#[pyo3(signature=(graph, source, target, selections, outcomes, treatments, conditioned_on, catalog, *, max_operations=4096, max_depth=24, max_support_rows=None, memory_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments)]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn identify_admg_conditional_transport_stage(
    py: Python<'_>,
    graph: PyRef<'_, Admg>,
    source: String,
    target: String,
    selections: Vec<String>,
    outcomes: Vec<String>,
    treatments: Vec<String>,
    conditioned_on: Vec<String>,
    catalog: &Bound<'_, PyAny>,
    max_operations: usize,
    max_depth: usize,
    max_support_rows: Option<crate::bridge::Limit<usize>>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<AdmgConditionalTransportStage> {
    let max_support_rows = crate::bridge::default_support_rows(max_support_rows);
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    // A name the graph does not carry is this route's invalid query, with its
    // recorded (reason code, detail) pair, like every other invalid coordinate.
    let coordinates = |variables: &[String]| -> PyResult<Arc<[VariableId]>> {
        variables
            .iter()
            .map(|name| {
                resolve(&graph.names, name).map_err(|_| {
                    crate::refusal(
                        antecedent::reason::reason_code!("invalid_argument"),
                        format!(
                            "admg_transport.invalid_query: {name:?} is not a variable of the graph"
                        ),
                    )
                })
            })
            .collect::<PyResult<Vec<_>>>()
            .map(Arc::from)
    };
    let query = ConditionalTransportQuery {
        base: ClassicalTransportQuery {
            outcomes: coordinates(&outcomes)?,
            treatments: coordinates(&treatments)?,
            source: source.into(),
            target: target.into(),
        },
        conditioned_on: coordinates(&conditioned_on)?,
    };
    let named = Admg { admg: graph.admg.clone(), names: graph.names.clone() };
    let catalog = parse_catalog(catalog, &named)?;
    let diagram = SelectionDiagram::try_new(
        graph.aligned_to_names(&graph.names)?,
        coordinates(&selections)?.to_vec(),
    )
    .map_err(|e| crate::value_err(e.to_string()))?;
    let search = SearchLimits { operations: max_operations, depth: max_depth };
    let (decision_diagram, decision_catalog) = (diagram.clone(), catalog.clone());
    let decision = crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_bytes, cancel);
        decide_admg_conditional_transport(
            &decision_diagram,
            &query,
            &decision_catalog,
            search,
            &ctx,
        )
        .map_err(identification_error)
    })?;
    Ok(AdmgConditionalTransportStage {
        decision,
        graph: named,
        diagram,
        catalog,
        search,
        max_support_rows,
        memory_bytes,
    })
}

/// Re-check a framed conditional artifact under the consumer's limits and
/// recompute every point (same search and evaluator as the producer).
#[pyfunction]
#[pyo3(signature=(artifact, *, max_search_operations=4096, max_search_depth=24, max_operations=None, max_depth=None, max_support_rows=None, max_laws=None, max_law_cells=None, memory_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments)]
fn consume_admg_conditional_transport_artifact(
    py: Python<'_>,
    artifact: &[u8],
    max_search_operations: usize,
    max_search_depth: usize,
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
    let (names, bytes) = unframe_named_artifact_within(
        PREFIX,
        artifact,
        "admg conditional transport",
        memory_bytes,
    )?;
    let defaults = AdmgConditionalConsumeLimits::default();
    let limits = AdmgConditionalConsumeLimits {
        search: SearchLimits { operations: max_search_operations, depth: max_search_depth },
        evaluation: ExactEvaluationLimits { operations: max_operations, depth: max_depth },
        max_support_rows,
        max_laws,
        max_law_cells,
        ..defaults
    };
    crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_bytes, cancel);
        let consumed = AdmgConditionalArtifactWire::consume_with_limits(&bytes, limits, &ctx)
            .map_err(io_error)?;
        crate::transport_exact_api::validate_artifact_names(
            &names,
            consumed.diagram.causal_graph(),
        )?;
        consumed
            .wire
            .check_variable_names(&names)
            .map_err(|e| io_error(IoError::AdmgConditional(e)))?;
        let mut payload = points_json(&consumed.requests, &consumed.distributions, &names);
        payload["proof"] =
            serde_json::to_value(&consumed.wire.proof).map_err(serialization_error)?;
        payload["premises_digest"] = consumed.wire.premises_digest.clone().into();
        payload["data_digest"] = consumed.wire.data_digest.clone().into();
        Ok(payload.to_string())
    })
}

/// Re-verify a framed proven-obstruction artifact: the two-model witness by
/// exact enumeration, the rule-2 moves and the reduced joint's s-hedge.
#[pyfunction]
#[pyo3(signature=(artifact, *, cancel=None))]
fn consume_admg_conditional_obstruction_artifact(
    py: Python<'_>,
    artifact: &[u8],
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<String> {
    let (names, bytes) =
        unframe_named_artifact(OBSTRUCTION_PREFIX, artifact, "admg conditional obstruction")?;
    crate::detach_catch(py, move || {
        let ctx = execution_context(0, None, cancel);
        let consumed = AdmgConditionalObstructionWire::consume(&bytes, &ctx).map_err(io_error)?;
        crate::transport_exact_api::validate_artifact_names(
            &names,
            consumed.diagram.causal_graph(),
        )?;
        consumed
            .wire
            .check_variable_names(&names)
            .map_err(|e| io_error(IoError::AdmgConditional(e)))?;
        let proof = &consumed.proof;
        let payload = serde_json::json!({
            "identification_status": "proven_non_transportable",
            "reason_code": "transport_proven_non_transportable",
            "detail": antecedent::reason::reason_details::admg_transport::PROVEN_NON_TRANSPORTABLE,
            "outcomes": names_of(&names, &proof.query().base.outcomes),
            "treatments": names_of(&names, &proof.query().base.treatments),
            "conditioned_on": names_of(&names, &proof.query().conditioned_on),
            "moved": names_of(&names, proof.moves()),
            "remaining": names_of(&names, proof.remaining()),
            "witness": witness_json(proof.witness(), &names),
            "premises_digest": consumed.wire.premises_digest,
        });
        Ok(payload.to_string())
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<AdmgConditionalTransportStage>()?;
    module.add_class::<PreparedAdmgConditionalTransportStage>()?;
    module.add_function(wrap_pyfunction!(identify_admg_conditional_transport_stage, module)?)?;
    module.add_function(wrap_pyfunction!(consume_admg_conditional_transport_artifact, module)?)?;
    module
        .add_function(wrap_pyfunction!(consume_admg_conditional_obstruction_artifact, module)?)?;
    Ok(())
}
