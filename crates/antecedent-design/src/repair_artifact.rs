//! Durable identification-repair artifact (`repair_search_receipt_v1`) and its
//! independent consumer.
//!
//! The artifact stores the repair's premises (the failed contract's family and
//! graph, query and limits, every declared candidate, the objective and the
//! search limits), its data lineage (the base evidence catalog of a transport
//! contract, or the base observed law of a back-door contract) and the report:
//! the unresolved obligations (ids, kinds, source proof step), every candidate
//! subset's classification with its failure reasons, derivation and hypothetical
//! evidence delta, the ranked sufficient subsets and the search receipt
//! (explored, unevaluated, beyond-depth). A premises digest, a data digest and a
//! report digest over both seal it.
//!
//! The consumer first checks the container, the version and the stored limits
//! against its own maxima before any work, then recomputes every digest. It then
//! replays each stored subset's family check from the stored hypothetical delta
//! with the family's own theorem checker (the transport identifier and verifier,
//! or the back-door identifier) and refuses a classification that differs, and
//! finally replays the whole search under the stored limits and accepts only an
//! identical report. A resealed edit of a candidate, an obligation, a
//! classification or the receipt is refused with
//! `repair_artifact.replay_mismatch` naming the section.
//!
//! A search stopped by a budget is retained as such: unevaluated subsets are
//! listed, never classified, and nothing in the artifact states that no repair
//! exists. Replay does not protect against a producer that states a different
//! contract or candidate universe and re-seals honestly (the artifact is then a
//! correct repair report of those stated inputs), and it does not check that the
//! arriving studies will deliver their declared evidence.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::plan_common::Carried;
use std::sync::Arc;

mod wire;

pub use wire::{
    AssumptionWire, BackdoorPremisesWire, CoordinateComponentsWire, CoordinateWire, DerivationWire,
    DurableStudyCandidateWire, ExpectedEvidenceWire, IdentificationPremisesWire, ObligationWire,
    RepairDataWire, RepairLimitsWire, RepairOutcomeWire, RepairPremisesWire, RepairReceiptWire,
    RepairReportWire, RepairStopWire, RepairVariableSchemaWire, SensitivityFindingWire,
    SensitivityMethodWire, TransportPremisesWire, ZTransportPremisesWire,
};

use antecedent_contract::{
    EvidenceObligation, EvidenceObligationKind, EvidenceObligationSpec, ObligationKind,
    ObligationProvenance, ObligationRecord, ObligationRegime, ObligationScope,
};
use antecedent_core::assumption::{AssumptionSource, AssumptionStatus};
use antecedent_core::{
    DistributionAvailability, EvidenceCatalog, EvidenceRegime, ExecutionContext, IdentityDomain,
    InterventionAssignment, NodeRef, SearchLimits, SearchReceipt, SearchStop, VariableId,
    reason_code,
};
use antecedent_graph::SelectionDiagram;
use antecedent_identify::{ClassicalTransportQuery, SidLimits};
use antecedent_io_core::convert::{from_cbor, to_cbor};
use antecedent_io_core::error::IoError;
use antecedent_io_core::query_wire::ValueWire;
use antecedent_io_core::transport_catalog_wire::{EvidenceCatalogWire, EvidenceRegimeWire};
use serde::{Deserialize, Serialize};

use crate::identification_repair::{
    FrontDoorRepairFamily, HedgeRepairFamily, InstrumentRepairFamily, SensitivityFinding,
    SensitivityRepairFamily,
};
use crate::plan_common::variable_ids as ids;
use crate::repair::{
    BackdoorRepairFamily, FailedContract, FamilyVerdict, REPAIR_RECEIPT_REGIONS, RepairCancelled,
    RepairClassification, RepairError, RepairFamily, RepairLimits, RepairObjective, RepairOutcome,
    RepairReport, TransportRepairFamily, repair,
};
use crate::{ZTransportFailureSnapshot, ZTransportRepairFamily};

use crate::study_candidate::{
    DurableStudyCandidate, ExpectedEvidence, StudyCostDeclaration, StudyKind, UnitRules,
};

/// Wire schema version.
pub(crate) const REPAIR_ARTIFACT_VERSION: u32 = 1;
/// Artifact kind.
pub(crate) const REPAIR_ARTIFACT_KIND: &str = "repair_search_receipt_v1";
/// Largest container, in bytes, a consumer reads.
pub(crate) const MAX_REPAIR_ARTIFACT_BYTES: usize = 8 * 1024 * 1024;
/// Most obligations a stored report may carry.
pub(crate) const MAX_REPAIR_OBLIGATIONS: usize = 1024;

/// Maxima a consumer accepts of a stored report's size, refused before any replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepairReadLimits {
    /// Largest container, in bytes.
    pub max_bytes: usize,
    /// Most outcomes beyond one per declared candidate. `None` admits as many as the report's
    /// own stored operation limit allows: a search charges one operation per subset it
    /// evaluates, so no more subsets than that are ever recorded, and a consumer bounds the
    /// stored operation limit by its context's fit work limit.
    pub max_outcomes: Option<usize>,
    /// Most obligations.
    pub max_obligations: usize,
}

impl Default for RepairReadLimits {
    fn default() -> Self {
        Self {
            max_bytes: MAX_REPAIR_ARTIFACT_BYTES,
            max_outcomes: None,
            max_obligations: MAX_REPAIR_OBLIGATIONS,
        }
    }
}

impl RepairReadLimits {
    /// The limits `ctx` admits: the container, outcomes and obligations are bounded by its
    /// memory limit, or the untrusted default when it sets none.
    #[must_use]
    pub fn within(ctx: &antecedent_core::ExecutionContext) -> Self {
        let budget = crate::error::read_budget(ctx);
        Self {
            max_bytes: budget,
            max_outcomes: Some(crate::error::budget_items(budget, 256)),
            max_obligations: crate::error::budget_items(budget, 4096),
        }
    }
}

const BODY_SECTION: &str = "repair_body";

/// A refused artifact: a registered reason code and a stable detail.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{detail}: {message}")]
pub struct RepairArtifactError {
    /// Registered runtime-refusal reason code.
    pub code: &'static str,
    /// Stable `repair_artifact.*` detail.
    pub detail: &'static str,
    /// Human-readable explanation.
    pub message: String,
}

impl RepairArtifactError {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            code: reason_code!("transport_not_certified"),
            detail: antecedent_core::reason_details::repair_artifact::INVALID_ARTIFACT,
            message: message.into(),
        }
    }

    fn unsupported_version(message: impl Into<String>) -> Self {
        Self {
            code: reason_code!("transport_not_certified"),
            detail: antecedent_core::reason_details::repair_artifact::UNSUPPORTED_VERSION,
            message: message.into(),
        }
    }

    fn bounds(message: impl Into<String>) -> Self {
        Self {
            code: reason_code!("route_not_supported"),
            detail: antecedent_core::reason_details::repair_artifact::BOUNDS_EXCEEDED,
            message: message.into(),
        }
    }

    fn budget(message: impl Into<String>) -> Self {
        Self {
            code: reason_code!("transport_budget_cancel"),
            detail: antecedent_core::reason_details::repair_artifact::BUDGET,
            message: message.into(),
        }
    }

    fn mismatch(section: &str, message: impl Into<String>) -> Self {
        Self {
            code: reason_code!("transport_not_certified"),
            detail: antecedent_core::reason_details::repair_artifact::REPLAY_MISMATCH,
            message: format!("{section}: {}", message.into()),
        }
    }

    fn from_io(error: &IoError) -> Self {
        match error {
            IoError::UnsupportedVersion { .. } | IoError::UnsupportedFormat { .. } => {
                Self::unsupported_version(error.to_string())
            }
            IoError::TooLarge => Self::bounds("the repair artifact exceeds the consumer bound"),
            other => Self::invalid(other.to_string()),
        }
    }
}

/// A durable, independently replayable identification-repair report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepairReportArtifact {
    /// Schema version.
    pub version: u32,
    /// `repair_search_receipt_v1`.
    pub kind: String,
    /// Premises.
    pub premises: RepairPremisesWire,
    /// Data lineage.
    pub data: RepairDataWire,
    /// Report.
    pub report: RepairReportWire,
    /// Digest of the premises.
    pub premises_digest: String,
    /// Digest of the data lineage.
    pub data_digest: String,
    /// Digest of both digests and the report.
    pub report_digest: String,
}

/// Maxima a consumer accepts; stored limits above them refuse before any work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RepairConsumeLimits {
    /// Most search operations a stored report may have run under; `None` is the context's fit
    /// work limit.
    pub operations: Option<usize>,
    /// Deepest search a stored report may have run under; `None` sets no separate cap: a repair
    /// search charges one operation per subset it evaluates, so depth is bounded by the
    /// operation count.
    pub depth: Option<usize>,
    /// Memory maximum (further lowered by the context's hard limit); `None` is the context's
    /// memory limit, and no cap when the context sets none.
    pub memory_limit_bytes: Option<u64>,
}

impl RepairConsumeLimits {
    /// The maxima `ctx` admits: operations up to its fit work limit, memory up to its memory
    /// limit (none when it sets none), and any search depth.
    #[must_use]
    pub fn within(ctx: &ExecutionContext) -> Self {
        Self {
            operations: Some(Self::operations_within(ctx)),
            depth: None,
            memory_limit_bytes: ctx.memory_limit_bytes(),
        }
    }

    /// The operation maximum `ctx` admits: its fit work limit.
    fn operations_within(ctx: &ExecutionContext) -> usize {
        usize::try_from(ctx.fit_work_limit()).unwrap_or(usize::MAX)
    }

    /// The operation maximum these limits impose under `ctx`.
    #[must_use]
    pub fn max_operations(&self, ctx: &ExecutionContext) -> usize {
        self.operations.unwrap_or_else(|| Self::operations_within(ctx))
    }

    /// The memory maximum these limits impose under `ctx`: the smaller of the declared one and
    /// the context's, or `None` when neither is set.
    #[must_use]
    pub fn max_memory_bytes(&self, ctx: &ExecutionContext) -> Option<u64> {
        match (self.memory_limit_bytes, ctx.memory_limit_bytes()) {
            (Some(declared), Some(hard)) => Some(declared.min(hard)),
            (declared, hard) => declared.or(hard),
        }
    }
}

/// The family a report was produced for, borrowed for export.
#[derive(Clone, Copy, Debug)]
pub enum RepairFamilyRef<'a> {
    /// A catalog-aware classical-transport contract.
    Transport(&'a TransportRepairFamily),
    /// A back-door adjustment contract.
    Backdoor(&'a BackdoorRepairFamily),
    /// A checked single-source z-transport missing-evidence contract.
    ZTransport(&'a ZTransportRepairFamily),
    /// A front-door adjustment contract.
    FrontDoor(&'a FrontDoorRepairFamily),
    /// An instrumental-variable contract.
    Instrument(&'a InstrumentRepairFamily),
    /// A hedge contract answered by experiments.
    Hedge(&'a HedgeRepairFamily),
    /// A sensitivity contract answered by measuring the confounder.
    Sensitivity(&'a SensitivityRepairFamily),
}

impl RepairFamilyRef<'_> {
    /// The family as the contract-neutral interface of a repair search.
    #[must_use]
    pub fn family(&self) -> &dyn RepairFamily {
        match self {
            Self::Transport(family) => *family,
            Self::Backdoor(family) => *family,
            Self::ZTransport(family) => *family,
            Self::FrontDoor(family) => *family,
            Self::Instrument(family) => *family,
            Self::Hedge(family) => *family,
            Self::Sensitivity(family) => *family,
        }
    }
}

// ----------------------------------------------------------------- helpers

fn raw(variables: &[VariableId]) -> Vec<u32> {
    variables.iter().map(|v| v.raw()).collect()
}

fn strings(values: &[Arc<str>]) -> Vec<String> {
    values.iter().map(ToString::to_string).collect()
}

fn arcs(values: &[String]) -> Arc<[Arc<str>]> {
    values.iter().map(|v| Arc::from(v.as_str())).collect()
}

/// Whether `nodes` are exactly the static variables `0..n` in order, the only
/// graph shape the wire (which carries no variable ids) can restore.
fn dense_static(nodes: &[NodeRef]) -> bool {
    nodes.iter().enumerate().all(|(i, node)| {
        u32::try_from(i).is_ok_and(|i| *node == NodeRef::Static(VariableId::from_raw(i)))
    })
}

type GraphRouteWires = (
    Option<TransportPremisesWire>,
    Option<BackdoorPremisesWire>,
    Option<ZTransportPremisesWire>,
    Option<IdentificationPremisesWire>,
    RepairDataWire,
);

/// The premises and data wires of a front-door, instrument or sensitivity contract.
fn graph_route_wires(
    dag: &antecedent_graph::Dag,
    treatment: VariableId,
    outcome: VariableId,
    population: &str,
    base_law: &[VariableId],
    finding: Option<SensitivityFindingWire>,
) -> Result<GraphRouteWires, RepairArtifactError> {
    if !dense_static(dag.nodes()) {
        return Err(RepairArtifactError::invalid(
            "a contract graph must be the dense static variables 0..n to be stored",
        ));
    }
    Ok((
        None,
        None,
        None,
        Some(IdentificationPremisesWire {
            graph: Some(
                antecedent_io_core::dag_to_wire(dag)
                    .map_err(|e| RepairArtifactError::invalid(e.to_string()))?,
            ),
            admg: None,
            treatment: treatment.raw(),
            outcome: outcome.raw(),
            population: population.to_owned(),
            finding,
        }),
        RepairDataWire { catalog: None, base_law: Some(raw(base_law)) },
    ))
}

fn digest<T: Serialize>(domain: IdentityDomain, value: &T) -> Result<String, RepairArtifactError> {
    antecedent_io_core::digest_hex(domain, value)
        .map_err(|e| RepairArtifactError::invalid(e.to_string()))
}

const fn objective_name(objective: RepairObjective) -> &'static str {
    match objective {
        RepairObjective::MinimizeCost => "minimize_cost",
        RepairObjective::MinimizeSampleBudget => "minimize_sample_budget",
    }
}

fn objective_from_name(name: &str) -> Result<RepairObjective, RepairArtifactError> {
    match name {
        "minimize_cost" => Ok(RepairObjective::MinimizeCost),
        "minimize_sample_budget" => Ok(RepairObjective::MinimizeSampleBudget),
        other => Err(RepairArtifactError::invalid(format!("unknown repair objective {other:?}"))),
    }
}

fn classification_from_name(name: &str) -> Result<RepairClassification, RepairArtifactError> {
    [
        RepairClassification::VerifiedSufficient,
        RepairClassification::Insufficient,
        RepairClassification::NotCertified,
        RepairClassification::Invalid,
        RepairClassification::Unevaluated,
    ]
    .into_iter()
    .find(|c| c.as_str() == name)
    .ok_or_else(|| RepairArtifactError::invalid(format!("unknown classification {name:?}")))
}

fn kind_from_name(name: &str) -> Result<StudyKind, RepairArtifactError> {
    StudyKind::from_name(name)
        .ok_or_else(|| RepairArtifactError::invalid(format!("unknown study kind {name:?}")))
}

/// The scope name, the horizon step and the coordinate of a scope. The name is the plain
/// label of every scope kind; the coordinate of a bound scope is stored apart and is absent for
/// the others, so an artifact written before bound scopes existed reads and writes unchanged.
fn scope_parts(scope: ObligationScope) -> (String, Option<u32>, Option<CoordinateWire>) {
    match scope {
        ObligationScope::Horizon { horizon } => ("horizon".to_owned(), Some(horizon), None),
        ObligationScope::Bound { coordinate } => {
            ("bound".to_owned(), None, Some(CoordinateWire::of(&coordinate)))
        }
        other => (other.as_str().to_owned(), None, None),
    }
}

fn scope_from_parts(
    name: &str,
    horizon: Option<u32>,
    coordinate: Option<&CoordinateWire>,
) -> Result<ObligationScope, RepairArtifactError> {
    let invalid = || RepairArtifactError::invalid(format!("unknown obligation scope {name:?}"));
    match (name, horizon, coordinate) {
        ("program", None, None) => Ok(ObligationScope::Program),
        ("factor", None, None) => Ok(ObligationScope::Factor),
        ("atom", None, None) => Ok(ObligationScope::Atom),
        ("horizon", Some(horizon), None) => Ok(ObligationScope::Horizon { horizon }),
        ("bound", None, Some(wire)) => {
            let coordinate = wire.to_coordinate().ok_or_else(|| {
                RepairArtifactError::invalid("a bound scope's coordinate is not canonical")
            })?;
            Ok(ObligationScope::Bound { coordinate })
        }
        _ => Err(invalid()),
    }
}

/// The classification a family verdict means, given whether an unresolved
/// assumption obligation (never satisfiable by a study) blocks certification.
fn classify_verdict(verdict: &FamilyVerdict, blocked: bool) -> RepairClassification {
    match verdict {
        FamilyVerdict::Sufficient(derivation) if !derivation.verified || blocked => {
            RepairClassification::NotCertified
        }
        FamilyVerdict::Sufficient(_) => RepairClassification::VerifiedSufficient,
        FamilyVerdict::Insufficient { .. } => RepairClassification::Insufficient,
        FamilyVerdict::NotCertified { .. } => RepairClassification::NotCertified,
        FamilyVerdict::Invalid { .. } => RepairClassification::Invalid,
    }
}

// --------------------------------------------------------------- obligations

fn obligation_wire(obligation: &EvidenceObligation) -> ObligationWire {
    let (scope, horizon, coordinate) = scope_parts(obligation.scope);
    ObligationWire {
        quantities: obligation
            .quantities
            .iter()
            .map(|(variable, quantity)| {
                (
                    variable.raw(),
                    antecedent_io_core::quantity_wire::ScientificQuantityWire::from(quantity),
                )
            })
            .collect(),
        id: obligation.id.to_string(),
        kind: obligation.kind.as_str().to_owned(),
        scope,
        horizon,
        coordinate,
        variables: raw(&obligation.variables),
        population: obligation.population.as_ref().map(ToString::to_string),
        interventions: raw(&obligation.regime.interventions),
        conditioned_on: raw(&obligation.regime.conditioned_on),
        joint: obligation.regime.joint,
        reason: obligation.reason.to_string(),
        required_slots: strings(&obligation.required_slots),
        min_additional_samples: obligation.min_additional_samples,
        family: obligation.provenance.family.to_string(),
        source: obligation.provenance.source.to_string(),
        proof_step: obligation.provenance.proof_step.as_ref().map(ToString::to_string),
    }
}

fn obligation_from_wire(wire: &ObligationWire) -> Result<EvidenceObligation, RepairArtifactError> {
    let kind = EvidenceObligationKind::from_name(&wire.kind).ok_or_else(|| {
        RepairArtifactError::invalid(format!("unknown obligation kind {:?}", wire.kind))
    })?;
    let obligation = EvidenceObligation::try_new(EvidenceObligationSpec {
        quantities: {
            let mut quantities = std::collections::BTreeMap::new();
            for (variable, wire) in &wire.quantities {
                let quantity = antecedent_contract::ScientificQuantity::try_from(wire.clone())
                    .map_err(RepairArtifactError::invalid)?;
                if quantities.insert(VariableId::from_raw(*variable), quantity).is_some() {
                    return Err(RepairArtifactError::invalid(
                        "duplicate scientific coordinate variable",
                    ));
                }
            }
            quantities
        },
        kind,
        scope: scope_from_parts(&wire.scope, wire.horizon, wire.coordinate.as_ref())?,
        variables: ids(&wire.variables),
        population: wire.population.as_deref().map(Arc::from),
        regime: ObligationRegime {
            interventions: ids(&wire.interventions),
            conditioned_on: ids(&wire.conditioned_on),
            joint: wire.joint,
        },
        reason: Arc::from(wire.reason.as_str()),
        required_slots: arcs(&wire.required_slots),
        min_additional_samples: wire.min_additional_samples,
        provenance: ObligationProvenance {
            family: Arc::from(wire.family.as_str()),
            source: Arc::from(wire.source.as_str()),
            proof_step: wire.proof_step.as_deref().map(Arc::from),
        },
    })
    .map_err(|e| RepairArtifactError::invalid(e.to_string()))?;
    if obligation.id.as_ref() != wire.id {
        return Err(RepairArtifactError::invalid(
            "a stored obligation id does not match its content",
        ));
    }
    Ok(obligation)
}

// --------------------------------------------------------------- candidates

fn evidence_wire(evidence: &ExpectedEvidence) -> ExpectedEvidenceWire {
    ExpectedEvidenceWire {
        population: evidence.population.to_string(),
        interventions: raw(&evidence.interventions),
        levels: evidence
            .intervention_values
            .iter()
            .map(|a| (a.variable.raw(), ValueWire::from_value(&a.value)))
            .collect(),
        conditioned_on: raw(&evidence.conditioned_on),
        measured: raw(&evidence.measured),
        separate_marginals: match &evidence.distribution {
            DistributionAvailability::Joint => None,
            DistributionAvailability::SeparateMarginals { variables } => Some(raw(variables)),
        },
    }
}

fn candidate_wire(candidate: &DurableStudyCandidate) -> DurableStudyCandidateWire {
    DurableStudyCandidateWire {
        semantic_id: candidate.semantic_id().to_string(),
        label: candidate.label.to_string(),
        kind: candidate.kind.as_str().to_owned(),
        population: candidate.population.to_string(),
        interventions: raw(&candidate.interventions),
        measured: raw(&candidate.measured),
        joint_measurement: candidate.joint_measurement,
        sample_size: candidate.sample_size,
        recruitment: candidate.recruitment.to_string(),
        timing: candidate.timing.to_string(),
        unit: candidate.unit_rules.unit.to_string(),
        cluster: candidate.unit_rules.cluster.as_ref().map(ToString::to_string),
        whole_cluster_sampling: candidate.unit_rules.whole_cluster_sampling,
        cost_units: candidate.cost.units,
        cost_unit_label: candidate.cost.unit_label.to_string(),
        sample_budget: candidate.cost.sample_budget,
        feasible: candidate.feasible,
        feasibility_notes: strings(&candidate.feasibility_notes),
        expected_evidence: candidate.expected_evidence.iter().map(evidence_wire).collect(),
        external_provider: candidate.external_provider.as_ref().map(ToString::to_string),
    }
}

fn candidate_from_wire(
    wire: &DurableStudyCandidateWire,
) -> Result<DurableStudyCandidate, RepairArtifactError> {
    let candidate = DurableStudyCandidate {
        label: Arc::from(wire.label.as_str()),
        kind: kind_from_name(&wire.kind)?,
        population: Arc::from(wire.population.as_str()),
        interventions: ids(&wire.interventions),
        measured: ids(&wire.measured),
        joint_measurement: wire.joint_measurement,
        sample_size: wire.sample_size,
        recruitment: Arc::from(wire.recruitment.as_str()),
        timing: Arc::from(wire.timing.as_str()),
        unit_rules: UnitRules {
            unit: Arc::from(wire.unit.as_str()),
            cluster: wire.cluster.as_deref().map(Arc::from),
            whole_cluster_sampling: wire.whole_cluster_sampling,
        },
        cost: StudyCostDeclaration {
            units: wire.cost_units,
            unit_label: Arc::from(wire.cost_unit_label.as_str()),
            sample_budget: wire.sample_budget,
        },
        feasible: wire.feasible,
        feasibility_notes: arcs(&wire.feasibility_notes),
        expected_evidence: wire
            .expected_evidence
            .iter()
            .map(|e| ExpectedEvidence {
                population: Arc::from(e.population.as_str()),
                interventions: ids(&e.interventions),
                intervention_values: e
                    .levels
                    .iter()
                    .map(|(v, x)| InterventionAssignment {
                        variable: VariableId::from_raw(*v),
                        value: x.to_value(),
                    })
                    .collect(),
                conditioned_on: ids(&e.conditioned_on),
                measured: ids(&e.measured),
                distribution: e
                    .separate_marginals
                    .as_ref()
                    .map_or(DistributionAvailability::Joint, |v| {
                        DistributionAvailability::SeparateMarginals { variables: ids(v) }
                    }),
            })
            .collect(),
        external_provider: wire.external_provider.as_deref().map(Arc::from),
    };
    if !candidate.accepts_semantic_id(&wire.semantic_id) {
        return Err(RepairArtifactError::invalid(
            "a stored candidate's semantic id does not match its content",
        ));
    }
    Ok(candidate)
}

impl DurableStudyCandidateWire {
    /// Encode a candidate, recording its semantic id.
    #[must_use]
    pub fn from_candidate(candidate: &DurableStudyCandidate) -> Self {
        candidate_wire(candidate)
    }

    /// Decode a candidate, verifying the stored semantic id against its content.
    ///
    /// # Errors
    /// `repair_artifact.invalid_artifact` for an unknown kind or a semantic id
    /// that does not match the content.
    #[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
    pub fn to_candidate(&self) -> Result<DurableStudyCandidate, RepairArtifactError> {
        candidate_from_wire(self)
    }
}

// ------------------------------------------------------------------ outcomes

fn regimes_wire(
    regimes: &[EvidenceRegime],
) -> Result<Vec<EvidenceRegimeWire>, RepairArtifactError> {
    let catalog = EvidenceCatalog::try_new([], regimes.to_vec(), [], None)
        .map_err(|e| RepairArtifactError::invalid(e.to_string()))?;
    Ok(EvidenceCatalogWire::from_catalog(&catalog).regimes)
}

fn outcome_wire(
    outcome: &RepairOutcome,
    delta: Option<Vec<EvidenceRegimeWire>>,
) -> RepairOutcomeWire {
    RepairOutcomeWire {
        candidates: strings(&outcome.candidates),
        classification: outcome.classification.as_str().to_owned(),
        cost_units: outcome.cost_units,
        cost_unit_label: outcome.cost_unit_label.as_ref().map(ToString::to_string),
        sample_budget: outcome.sample_budget,
        reasons: outcome.reasons.clone(),
        addressed: strings(&outcome.addressed),
        unmet: strings(&outcome.unmet),
        derivation: outcome.derivation.as_ref().map(|d| DerivationWire {
            checker: d.checker.to_owned(),
            steps: d.steps.clone(),
            verified: d.verified,
        }),
        delta,
    }
}

fn stop_wire(receipt: &SearchReceipt) -> RepairStopWire {
    RepairStopWire {
        stop: receipt.stop.code().to_owned(),
        operations_limit: receipt.operations_limit,
        depth_limit: receipt.depth_limit,
        memory_limit_bytes: receipt.memory_limit_bytes,
        operations_consumed: receipt.operations_consumed,
        depth_reached: receipt.depth_reached,
        explored: receipt.explored.clone(),
        unevaluated: receipt.unevaluated.clone(),
    }
}

fn outcome_name(report: &RepairReport) -> &'static str {
    match report.status() {
        None => "repaired",
        Some((_, antecedent_core::reason_details::identification_repair::BUDGET)) => "exhausted",
        Some(_) => "none_certified",
    }
}

// --------------------------------------------------------------------- build

impl RepairReportArtifact {
    /// Export a finished repair as a sealed `repair_search_receipt_v1` artifact.
    ///
    /// `candidates` are every candidate the repair was declared over (invalid
    /// ones included, so a consumer can replay the refusal), and `family` the
    /// failed contract `report` was produced for.
    ///
    /// # Errors
    /// `repair_artifact.budget` for a report that cancellation stopped (no
    /// consumer could replay it); `repair_artifact.invalid_artifact` for a
    /// report that does not belong to `family` or `candidates`, a graph the wire
    /// cannot restore, or an encoding failure.
    #[allow(clippy::too_many_lines, reason = "One explicit wire encoding of the report")]
    pub fn build(
        family: RepairFamilyRef<'_>,
        candidates: &[DurableStudyCandidate],
        report: &RepairReport,
    ) -> Result<Self, RepairArtifactError> {
        let owner = family.family();
        if owner.family_id() != report.family || owner.contract_id() != report.contract {
            return Err(RepairArtifactError::invalid(
                "the report was not produced for this repair family and contract",
            ));
        }
        if report.receipt.stop.as_ref().is_some_and(|r| r.stop == SearchStop::Cancelled) {
            return Err(RepairArtifactError::budget(
                "a repair stopped by cancellation cannot be replayed; repair again to export it",
            ));
        }
        // The semantic id covers every field but the label, so (id, label) holds a candidate's
        // whole identity and no caller order survives the sort.
        let declared: Vec<&DurableStudyCandidate> = antecedent_core::canonical_order::multiset(
            candidates
                .iter()
                .map(|candidate| {
                    (candidate.semantic_id(), Arc::clone(&candidate.label), Carried(candidate))
                })
                .collect(),
        )
        .into_iter()
        .map(|(_, _, candidate)| candidate.0)
        .collect();
        let limits = report.receipt.limits;
        let (transport, backdoor, z_transport, identification, data) = match family {
            RepairFamilyRef::Transport(f) => {
                let diagram = f.diagram();
                if !dense_static(diagram.causal_graph().nodes()) {
                    return Err(RepairArtifactError::invalid(
                        "a transport graph must be the dense static variables 0..n to be stored",
                    ));
                }
                let query = f.query();
                (
                    Some(TransportPremisesWire {
                        graph: antecedent_io_core::admg_to_wire(diagram.causal_graph())
                            .map_err(|e| RepairArtifactError::invalid(e.to_string()))?,
                        selection_targets: raw(diagram.selection_targets()),
                        outcomes: raw(&query.outcomes),
                        treatments: raw(&query.treatments),
                        source: query.source.to_string(),
                        target: query.target.to_string(),
                        sid_steps: f.sid_limits().steps,
                        sid_depth: f.sid_limits().depth,
                    }),
                    None,
                    None,
                    None,
                    RepairDataWire {
                        catalog: Some(EvidenceCatalogWire::from_catalog(f.base_catalog())),
                        base_law: None,
                    },
                )
            }
            RepairFamilyRef::Backdoor(f) => {
                if !dense_static(f.dag().nodes()) {
                    return Err(RepairArtifactError::invalid(
                        "a back-door graph must be the dense static variables 0..n to be stored",
                    ));
                }
                let assumptions = f
                    .unresolved_obligations()
                    .iter()
                    .filter(|o| o.provenance.family.as_ref() == "assumption_record")
                    .map(|o| {
                        let (scope, horizon, coordinate) = scope_parts(o.scope);
                        AssumptionWire {
                            id: o.provenance.source.to_string(),
                            scope,
                            horizon,
                            coordinate,
                            description: o.reason.to_string(),
                            required_check: o
                                .provenance
                                .proof_step
                                .as_ref()
                                .map(ToString::to_string),
                        }
                    })
                    .collect();
                (
                    None,
                    Some(BackdoorPremisesWire {
                        graph: antecedent_io_core::dag_to_wire(f.dag())
                            .map_err(|e| RepairArtifactError::invalid(e.to_string()))?,
                        treatment: f.treatment().raw(),
                        outcome: f.outcome().raw(),
                        population: f.population().to_owned(),
                        assumptions,
                    }),
                    None,
                    None,
                    RepairDataWire { catalog: None, base_law: Some(raw(&f.base_law())) },
                )
            }
            RepairFamilyRef::ZTransport(f) => {
                let snapshot = f
                    .snapshot()
                    .to_wire()
                    .map_err(|e| RepairArtifactError::invalid(e.to_string()))?;
                let data =
                    RepairDataWire { catalog: Some(snapshot.catalog.clone()), base_law: None };
                (
                    None,
                    None,
                    Some(ZTransportPremisesWire {
                        snapshot,
                        sid_steps: f.sid_limits().steps,
                        sid_depth: f.sid_limits().depth,
                    }),
                    None,
                    data,
                )
            }
            RepairFamilyRef::FrontDoor(f) => graph_route_wires(
                f.dag(),
                f.treatment(),
                f.outcome(),
                f.population(),
                &f.base_law(),
                None,
            )?,
            RepairFamilyRef::Instrument(f) => graph_route_wires(
                f.dag(),
                f.treatment(),
                f.outcome(),
                f.population(),
                &f.base_law(),
                None,
            )?,
            RepairFamilyRef::Sensitivity(f) => {
                let finding = f.finding();
                graph_route_wires(
                    f.dag(),
                    f.treatment(),
                    f.outcome(),
                    f.population(),
                    &f.base_law(),
                    Some(SensitivityFindingWire {
                        method: finding.method.into(),
                        strength: finding.strength,
                        robust: finding.robust,
                    }),
                )?
            }
            RepairFamilyRef::Hedge(f) => {
                if !dense_static(f.admg().nodes()) {
                    return Err(RepairArtifactError::invalid(
                        "a hedge graph must be the dense static variables 0..n to be stored",
                    ));
                }
                (
                    None,
                    None,
                    None,
                    Some(IdentificationPremisesWire {
                        graph: None,
                        admg: Some(
                            antecedent_io_core::admg_to_wire(f.admg())
                                .map_err(|e| RepairArtifactError::invalid(e.to_string()))?,
                        ),
                        treatment: f.treatment().raw(),
                        outcome: f.outcome().raw(),
                        population: f.population().to_owned(),
                        finding: None,
                    }),
                    RepairDataWire { catalog: None, base_law: Some(raw(&f.base_law())) },
                )
            }
        };
        let outcomes = encode_repair_outcomes(owner, &report.outcomes, &declared)?;
        let receipt = &report.receipt;
        RepairReportArtifact {
            version: REPAIR_ARTIFACT_VERSION,
            kind: REPAIR_ARTIFACT_KIND.to_owned(),
            premises: RepairPremisesWire {
                family: owner.family_id().to_owned(),
                contract: owner.contract_id(),
                objective: objective_name(report.objective).to_owned(),
                transport,
                backdoor,
                z_transport,
                identification,
                variable_schema: None,
                candidates: declared.iter().map(|c| candidate_wire(c)).collect(),
                limits: RepairLimitsWire {
                    operations: limits.search.operations,
                    depth: limits.search.depth,
                    memory_limit_bytes: limits.memory_limit_bytes,
                },
            },
            data,
            report: RepairReportWire {
                obligations: report.obligations.iter().map(obligation_wire).collect(),
                outcomes,
                ranked_sufficient: report.ranked_sufficient.clone(),
                receipt: RepairReceiptWire {
                    operations_consumed: receipt.operations_consumed,
                    depth_reached: receipt.depth_reached,
                    memory_limit_bytes: receipt.memory_limit_bytes,
                    explored: receipt.explored.clone(),
                    unevaluated: receipt.unevaluated.clone(),
                    unevaluated_total: receipt.unevaluated_total,
                    dominated_skipped: receipt.dominated_skipped,
                    beyond_declared_depth: receipt.beyond_declared_depth,
                    stop: receipt.stop.as_ref().map(stop_wire),
                },
                status: report.status().map(|(c, d)| (c.to_owned(), d.to_owned())),
                outcome: outcome_name(report).to_owned(),
            },
            premises_digest: String::new(),
            data_digest: String::new(),
            report_digest: String::new(),
        }
        .sealed()
    }

    /// Bind an ordered schema supplied by the named original producer. This changes
    /// the premises and report digests; it does not upgrade a previously retained identity.
    ///
    /// # Errors
    /// Names do not match the stored graph or cannot be encoded.
    pub fn with_variable_names(mut self, names: Vec<String>) -> Result<Self, RepairArtifactError> {
        self.premises.variable_schema = Some(RepairVariableSchemaWire { version: 1, names });
        self.check_shape(RepairReadLimits::default())?;
        self.sealed()
    }

    /// Recompute the premises, data and report digests of this artifact (after an
    /// edit, to re-seal it).
    ///
    /// # Errors
    /// Encoding failure.
    pub fn sealed(mut self) -> Result<Self, RepairArtifactError> {
        self.premises_digest = digest(IdentityDomain::Identification, &self.premises)?;
        self.data_digest = digest(IdentityDomain::Identification, &self.data)?;
        self.report_digest = digest(
            IdentityDomain::Claim,
            &(&self.premises_digest, &self.data_digest, &self.report),
        )?;
        Ok(self)
    }

    /// The stored obligations, each re-validated and its id re-derived.
    ///
    /// # Errors
    /// An obligation whose content does not match its id or violates the
    /// obligation contract.
    pub fn obligations(&self) -> Result<Vec<EvidenceObligation>, RepairArtifactError> {
        self.report.obligations.iter().map(obligation_from_wire).collect()
    }

    /// The stored candidates, each with its semantic id re-derived.
    ///
    /// # Errors
    /// A candidate whose content does not match its stored semantic id.
    pub fn candidates(&self) -> Result<Vec<DurableStudyCandidate>, RepairArtifactError> {
        self.premises.candidates.iter().map(candidate_from_wire).collect()
    }

    // ------------------------------------------------------------- container

    /// Serialize through the checksummed, sectioned container.
    ///
    /// # Errors
    /// A blank artifact id, an oversized payload or an encoding failure.
    pub fn to_bytes(&self, artifact_id: &str) -> Result<Vec<u8>, RepairArtifactError> {
        if artifact_id.trim().is_empty() {
            return Err(RepairArtifactError::invalid("missing artifact id"));
        }
        let body = to_cbor(self).map_err(|e| RepairArtifactError::from_io(&e))?;
        antecedent_io_core::encode_container(
            &antecedent_io_core::ArtifactContainer {
                kind: REPAIR_ARTIFACT_KIND,
                note: "repair_search_receipt",
                // Writing what was computed is always allowed; readers admit.
                max_bytes: None,
                artifact_id,
                library_version: env!("CARGO_PKG_VERSION"),
            },
            &[antecedent_io_core::OutSection {
                id: BODY_SECTION,
                content_type: antecedent_io_core::CONTENT_CBOR,
                bytes: &body,
            }],
        )
        .map_err(|error| match error {
            antecedent_io_core::CodecError::FileTooLarge => {
                RepairArtifactError::bounds("the repair artifact is too large")
            }
            antecedent_io_core::CodecError::MissingArtifactId => {
                RepairArtifactError::invalid("missing artifact id")
            }
            other => RepairArtifactError::from_io(&other.into_io("repair artifact")),
        })
    }

    /// Decode a container under the bounded reader. The decoded artifact is not
    /// trusted until [`Self::consume`] replays it.
    ///
    /// # Errors
    /// `repair_artifact.bounds_exceeded` for an oversized container or section,
    /// `repair_artifact.unsupported_version` for another version or kind, and
    /// `repair_artifact.invalid_artifact` for a corrupt container, another
    /// layout or a report beyond the declared collection bounds.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RepairArtifactError> {
        Self::from_bytes_with_limits(bytes, RepairReadLimits::default())
    }

    /// [`Self::from_bytes`] admitting the sizes `ctx`'s memory limit allows instead of the
    /// untrusted-input defaults.
    ///
    /// # Errors
    /// As [`Self::from_bytes_with_limits`].
    pub fn from_bytes_within(
        bytes: &[u8],
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, RepairArtifactError> {
        Self::from_bytes_with_limits(bytes, RepairReadLimits::within(ctx))
    }

    /// [`Self::from_bytes_within`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::from_bytes_within`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn from_bytes_expecting_within(
        bytes: &[u8],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, RepairArtifactError> {
        antecedent_io_core::bind_retained_artifact(bytes, retained)
            .map_err(|error| RepairArtifactError::from_io(&error))?;
        Self::from_bytes_within(bytes, ctx)
    }

    /// [`Self::from_bytes`], admitting only the artifact the consumer retained: the bytes bind
    /// to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_expecting(
        bytes: &[u8],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, RepairArtifactError> {
        antecedent_io_core::bind_retained_artifact(bytes, retained)
            .map_err(|error| RepairArtifactError::from_io(&error))?;
        Self::from_bytes(bytes)
    }

    /// [`Self::from_bytes`] under the caller's maxima instead of the defaults.
    ///
    /// # Errors
    /// Those of [`Self::from_bytes`], with `limits` in place of the default bounds.
    pub fn from_bytes_with_limits(
        bytes: &[u8],
        limits: RepairReadLimits,
    ) -> Result<Self, RepairArtifactError> {
        let parts = antecedent_io_core::decode_container(
            REPAIR_ARTIFACT_KIND,
            limits.max_bytes,
            &[BODY_SECTION],
            bytes,
        )
        .map_err(|error| match error {
            antecedent_io_core::CodecError::FileTooLarge => {
                RepairArtifactError::bounds("the repair artifact is too large")
            }
            antecedent_io_core::CodecError::SectionsTooLarge => {
                RepairArtifactError::bounds("the repair body section is too large")
            }
            antecedent_io_core::CodecError::Layout => RepairArtifactError::unsupported_version(
                "unsupported repair artifact kind or layout",
            ),
            other => RepairArtifactError::from_io(&other.into_io("repair artifact")),
        })?;
        let Ok([body]) = <[Vec<u8>; 1]>::try_from(parts) else {
            return Err(RepairArtifactError::unsupported_version(
                "unsupported repair artifact kind or layout",
            ));
        };
        let artifact: Self = from_cbor(&body).map_err(|e| RepairArtifactError::from_io(&e))?;
        artifact.check_shape(limits)?;
        Ok(artifact)
    }

    /// [`Self::from_bytes_with_limits`], admitting only the artifact the consumer retained: the
    /// bytes bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they
    /// are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes_with_limits`], and `external_binding_mismatch` when the bytes are
    /// not the retained artifact.
    pub fn from_bytes_with_limits_expecting(
        bytes: &[u8],
        limits: RepairReadLimits,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, RepairArtifactError> {
        antecedent_io_core::bind_retained_artifact(bytes, retained)
            .map_err(|error| RepairArtifactError::from_io(&error))?;
        Self::from_bytes_with_limits(bytes, limits)
    }

    fn check_shape(&self, limits: RepairReadLimits) -> Result<(), RepairArtifactError> {
        if self.version != REPAIR_ARTIFACT_VERSION || self.kind != REPAIR_ARTIFACT_KIND {
            return Err(RepairArtifactError::unsupported_version(
                "unsupported repair artifact version",
            ));
        }
        if let Some(schema) = &self.premises.variable_schema {
            let count = match (
                &self.premises.transport,
                &self.premises.backdoor,
                &self.premises.z_transport,
                &self.premises.identification,
            ) {
                (Some(t), None, None, None) => Some(t.graph.node_count),
                (None, Some(b), None, None) => Some(b.graph.node_count),
                (None, None, Some(z), None) => Some(z.snapshot.graph.node_count),
                (None, None, None, Some(i)) => match (&i.graph, &i.admg) {
                    (Some(g), None) => Some(g.node_count + u32::from(i.finding.is_some())),
                    (None, Some(g)) => Some(g.node_count),
                    _ => None,
                },
                _ => None,
            };
            let unique: std::collections::BTreeSet<_> = schema.names.iter().collect();
            if schema.version != 1
                || count.map(|n| n as usize) != Some(schema.names.len())
                || unique.len() != schema.names.len()
                || schema.names.iter().any(|name| name.trim().is_empty() || name.len() > 4096)
            {
                return Err(RepairArtifactError::invalid("invalid ordered variable schema"));
            }
        }
        let receipt = &self.report.receipt;
        if self.report.outcomes.len()
            > limits
                .max_outcomes
                .unwrap_or(self.premises.limits.operations)
                .saturating_add(self.premises.candidates.len())
                .saturating_add(REPAIR_RECEIPT_REGIONS)
            || self.report.obligations.len() > limits.max_obligations
            || receipt.explored.len() > REPAIR_RECEIPT_REGIONS
            || receipt.unevaluated.len() > REPAIR_RECEIPT_REGIONS
            || receipt.stop.as_ref().is_some_and(|s| {
                s.explored.len() > REPAIR_RECEIPT_REGIONS
                    || s.unevaluated.len() > REPAIR_RECEIPT_REGIONS
            })
        {
            return Err(RepairArtifactError::bounds(
                "a stored collection exceeds the repair artifact's declared bounds",
            ));
        }
        Ok(())
    }
}

fn encode_repair_outcomes(
    owner: &dyn RepairFamily,
    outcomes_in: &[RepairOutcome],
    declared: &[&DurableStudyCandidate],
) -> Result<Vec<RepairOutcomeWire>, RepairArtifactError> {
    let mut outcomes = Vec::with_capacity(outcomes_in.len());
    for outcome in outcomes_in {
        let delta = match outcome.classification {
            RepairClassification::Invalid | RepairClassification::Unevaluated => None,
            _ => {
                let members = outcome
                    .candidates
                    .iter()
                    .map(|id| {
                        // `declared` is ordered by id, so the first candidate of an id is found
                        // by partition.
                        let first =
                            declared.partition_point(|candidate| candidate.semantic_id() < *id);
                        declared.get(first).copied().filter(|c| c.semantic_id() == *id).ok_or_else(
                            || {
                                RepairArtifactError::invalid(format!(
                                    "an outcome names candidate {id}, which was not declared"
                                ))
                            },
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let regimes = owner
                    .hypothetical_regimes(&members)
                    .map_err(|reasons| RepairArtifactError::invalid(reasons.join("; ")))?;
                Some(regimes_wire(&regimes)?)
            }
        };
        outcomes.push(outcome_wire(outcome, delta));
    }
    Ok(outcomes)
}

// -------------------------------------------------------------------- consume

/// A family rebuilt from stored premises and data.
#[doc(hidden)]
pub enum Rebuilt {
    Transport(Box<TransportRepairFamily>),
    Backdoor(Box<BackdoorRepairFamily>),
    ZTransport(Box<ZTransportRepairFamily>),
    FrontDoor(Box<FrontDoorRepairFamily>),
    Instrument(Box<InstrumentRepairFamily>),
    Hedge(Box<HedgeRepairFamily>),
    Sensitivity(Box<SensitivityRepairFamily>),
}

impl Rebuilt {
    #[doc(hidden)]
    #[must_use]
    pub fn family(&self) -> &dyn RepairFamily {
        match self {
            Self::Transport(family) => &**family,
            Self::Backdoor(family) => &**family,
            Self::ZTransport(family) => &**family,
            Self::FrontDoor(family) => &**family,
            Self::Instrument(family) => &**family,
            Self::Hedge(family) => &**family,
            Self::Sensitivity(family) => &**family,
        }
    }

    fn reference(&self) -> RepairFamilyRef<'_> {
        match self {
            Self::Transport(family) => RepairFamilyRef::Transport(family),
            Self::Backdoor(family) => RepairFamilyRef::Backdoor(family),
            Self::ZTransport(family) => RepairFamilyRef::ZTransport(family),
            Self::FrontDoor(family) => RepairFamilyRef::FrontDoor(family),
            Self::Instrument(family) => RepairFamilyRef::Instrument(family),
            Self::Hedge(family) => RepairFamilyRef::Hedge(family),
            Self::Sensitivity(family) => RepairFamilyRef::Sensitivity(family),
        }
    }
}

fn repair_error_to_artifact(error: &RepairError, replay: bool) -> RepairArtifactError {
    if error.code == reason_code!("transport_budget_cancel") {
        RepairArtifactError::budget(format!("the replay stopped: {}", error.message))
    } else if replay {
        RepairArtifactError::invalid(format!("the report does not replay: {error}"))
    } else {
        RepairArtifactError::invalid(error.to_string())
    }
}

fn rebuild_z_transport(
    z: &ZTransportPremisesWire,
    data: &RepairDataWire,
    ctx: &ExecutionContext,
) -> Result<Rebuilt, RepairArtifactError> {
    let limits = SidLimits { steps: z.sid_steps, depth: z.sid_depth };
    let snapshot = ZTransportFailureSnapshot::from_wire(&z.snapshot, limits, ctx)
        .map_err(|e| RepairArtifactError::invalid(e.to_string()))?;
    if data.base_law.is_some() || data.catalog.as_ref() != Some(&z.snapshot.catalog) {
        return Err(RepairArtifactError::invalid(
            "z-transport data must equal the frozen snapshot catalog",
        ));
    }
    Ok(Rebuilt::ZTransport(Box::new(
        ZTransportRepairFamily::try_new(snapshot, limits)
            .map_err(|e| repair_error_to_artifact(&e, true))?,
    )))
}

/// Rebuild a front-door, instrument, hedge or sensitivity family from its stored
/// premises and base law.
fn rebuild_identification(
    name: &str,
    i: &IdentificationPremisesWire,
    data: &RepairDataWire,
) -> Result<Rebuilt, RepairArtifactError> {
    if data.catalog.is_some() {
        return Err(RepairArtifactError::invalid("a graph contract stores no catalog"));
    }
    let base_law = data
        .base_law
        .as_ref()
        .ok_or_else(|| RepairArtifactError::invalid("a graph contract stores its base law"))?
        .iter()
        .copied()
        .map(VariableId::from_raw);
    let (treatment, outcome) = (VariableId::from_raw(i.treatment), VariableId::from_raw(i.outcome));
    let population = i.population.as_str();
    let dag = || {
        i.graph
            .as_ref()
            .ok_or_else(|| RepairArtifactError::invalid("this contract stores a directed graph"))
            .and_then(|g| {
                antecedent_io_core::dag_from_wire(g)
                    .map_err(|e| RepairArtifactError::invalid(e.to_string()))
            })
    };
    let refused = |e: RepairError| repair_error_to_artifact(&e, true);
    Ok(match (name, &i.admg, &i.finding) {
        ("frontdoor", None, None) => Rebuilt::FrontDoor(Box::new(
            FrontDoorRepairFamily::try_new(dag()?, treatment, outcome, population, base_law)
                .map_err(refused)?,
        )),
        ("instrument", None, None) => Rebuilt::Instrument(Box::new(
            InstrumentRepairFamily::try_new(dag()?, treatment, outcome, population, base_law)
                .map_err(refused)?,
        )),
        ("sensitivity", None, Some(finding)) => Rebuilt::Sensitivity(Box::new(
            SensitivityRepairFamily::try_new(
                dag()?,
                treatment,
                outcome,
                population,
                base_law,
                SensitivityFinding {
                    method: finding.method.into(),
                    strength: finding.strength,
                    robust: finding.robust,
                },
            )
            .map_err(refused)?,
        )),
        ("hedge", Some(admg), None) if i.graph.is_none() => {
            let admg = antecedent_io_core::admg_from_wire(admg)
                .map_err(|e| RepairArtifactError::invalid(e.to_string()))?;
            Rebuilt::Hedge(Box::new(
                HedgeRepairFamily::try_new(admg, treatment, outcome, population, base_law)
                    .map_err(refused)?,
            ))
        }
        _ => {
            return Err(RepairArtifactError::invalid(
                "the artifact names an unknown graph contract or an inconsistent premises layout",
            ));
        }
    })
}

#[doc(hidden)]
pub fn rebuild(
    artifact: &RepairReportArtifact,
    ctx: &ExecutionContext,
) -> Result<Rebuilt, RepairArtifactError> {
    let premises = &artifact.premises;
    let rebuilt = match (
        premises.family.as_str(),
        &premises.transport,
        &premises.backdoor,
        &premises.z_transport,
        &premises.identification,
    ) {
        (
            name @ ("frontdoor" | "instrument" | "hedge" | "sensitivity"),
            None,
            None,
            None,
            Some(i),
        ) => rebuild_identification(name, i, &artifact.data)?,
        ("transport", Some(t), None, None, None) => {
            let catalog = artifact
                .data
                .catalog
                .as_ref()
                .ok_or_else(|| {
                    RepairArtifactError::invalid("a transport artifact stores its base catalog")
                })?
                .to_catalog()
                .map_err(|e| RepairArtifactError::invalid(e.to_string()))?;
            let graph = antecedent_io_core::admg_from_wire(&t.graph)
                .map_err(|e| RepairArtifactError::invalid(e.to_string()))?;
            let diagram = SelectionDiagram::try_new(graph, ids(&t.selection_targets).to_vec())
                .map_err(|e| RepairArtifactError::invalid(e.to_string()))?;
            let query = ClassicalTransportQuery {
                outcomes: ids(&t.outcomes),
                treatments: ids(&t.treatments),
                source: Arc::from(t.source.as_str()),
                target: Arc::from(t.target.as_str()),
            };
            Rebuilt::Transport(Box::new(
                TransportRepairFamily::try_new(
                    diagram,
                    query,
                    catalog,
                    SidLimits { steps: t.sid_steps, depth: t.sid_depth },
                    ctx,
                )
                .map_err(|e| repair_error_to_artifact(&e, true))?,
            ))
        }
        ("backdoor", None, Some(b), None, None) => {
            let dag = antecedent_io_core::dag_from_wire(&b.graph)
                .map_err(|e| RepairArtifactError::invalid(e.to_string()))?;
            let base_law = artifact
                .data
                .base_law
                .as_ref()
                .ok_or_else(|| {
                    RepairArtifactError::invalid("a back-door artifact stores its base law")
                })?
                .iter()
                .copied()
                .map(VariableId::from_raw);
            let mut records = Vec::with_capacity(b.assumptions.len());
            for a in &b.assumptions {
                let mut record = ObligationRecord::new(
                    a.id.as_str(),
                    scope_from_parts(&a.scope, a.horizon, a.coordinate.as_ref())?,
                    AssumptionSource::UserDeclared,
                    ObligationKind::CheckNotRun,
                    AssumptionStatus::Declared,
                    a.description.as_str(),
                );
                if let Some(check) = &a.required_check {
                    record = record.with_required_check(check.as_str());
                }
                records.push(record);
            }
            Rebuilt::Backdoor(Box::new(
                BackdoorRepairFamily::try_new(
                    dag,
                    VariableId::from_raw(b.treatment),
                    VariableId::from_raw(b.outcome),
                    b.population.as_str(),
                    base_law,
                    &records,
                )
                .map_err(|e| repair_error_to_artifact(&e, true))?,
            ))
        }
        ("z_transport", None, None, Some(z), None) => rebuild_z_transport(z, &artifact.data, ctx)?,
        _ => {
            return Err(RepairArtifactError::invalid(
                "the artifact names an unknown repair family or an inconsistent premises layout",
            ));
        }
    };
    check_rebuilt_contract(&rebuilt, premises)?;
    Ok(rebuilt)
}

fn check_rebuilt_contract(
    rebuilt: &Rebuilt,
    premises: &RepairPremisesWire,
) -> Result<(), RepairArtifactError> {
    let family = rebuilt.family();
    if family.family_id() != premises.family || family.contract_id() != premises.contract {
        return Err(RepairArtifactError::mismatch(
            "contract",
            "the stored contract identity differs from the contract its premises describe",
        ));
    }
    Ok(())
}

fn first_difference<T: PartialEq>(
    section: &str,
    stored: &T,
    replayed: &T,
) -> Result<(), RepairArtifactError> {
    if stored == replayed {
        Ok(())
    } else {
        Err(RepairArtifactError::mismatch(
            section,
            "the replayed repair differs from the stored report",
        ))
    }
}

impl RepairReportArtifact {
    /// Replay the whole repair under the stored limits and accept only an
    /// identical report.
    ///
    /// Stored limits above `limits` (or a stored memory cap above the smaller
    /// of `limits` and the context's hard limit) refuse before any work. The
    /// stored digests are recomputed, then each stored subset's family check is
    /// replayed from its stored hypothetical delta with the family's own theorem
    /// checker and must reproduce the stored classification, and finally the
    /// whole search is replayed and must reproduce every candidate, obligation,
    /// classification, derivation and receipt. A replay that cancellation stops
    /// is `repair_artifact.budget`: the artifact is neither accepted nor refuted.
    ///
    /// # Errors
    /// `repair_artifact.bounds_exceeded` for unaffordable stored limits;
    /// `repair_artifact.budget` for a replay stopped as above;
    /// `repair_artifact.unsupported_version` for another version or kind;
    /// `repair_artifact.invalid_artifact` for a digest that does not match,
    /// undecodable premises or a replay the repair refuses;
    /// `repair_artifact.replay_mismatch` for any stored section the replay does
    /// not reproduce.
    pub fn consume(
        &self,
        limits: RepairConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<RepairReport, RepairArtifactError> {
        self.consume_with_read_limits(limits, RepairReadLimits::default(), ctx)
    }

    /// [`Self::consume`] accepting the stored-report sizes `read` allows instead of the defaults.
    ///
    /// # Errors
    /// Those of [`Self::consume`], with `read` in place of the default size bounds.
    pub fn consume_with_read_limits(
        &self,
        limits: RepairConsumeLimits,
        read: RepairReadLimits,
        ctx: &ExecutionContext,
    ) -> Result<RepairReport, RepairArtifactError> {
        self.check_shape(read)?;
        let stored = self.premises.limits;
        let memory_cap = limits.max_memory_bytes(ctx);
        let effective = self.report.receipt.memory_limit_bytes;
        if stored.operations > limits.max_operations(ctx)
            || limits.depth.is_some_and(|depth| stored.depth > depth)
            || memory_cap.is_some_and(|cap| {
                // `u64::MAX` records a search that ran with no memory limit; the replay runs
                // under the consumer's own limit, so only a recorded finite cap is compared.
                (stored.memory_limit_bytes != u64::MAX && stored.memory_limit_bytes > cap)
                    || (effective != u64::MAX && effective > cap)
            })
        {
            return Err(RepairArtifactError::bounds(
                "the artifact's stored repair limits exceed this consumer's maxima",
            ));
        }
        if effective > stored.memory_limit_bytes {
            return Err(RepairArtifactError::invalid(
                "the stored effective memory cap exceeds the declared cap",
            ));
        }
        let resealed = self.clone().sealed()?;
        if resealed.premises_digest != self.premises_digest
            || resealed.data_digest != self.data_digest
            || resealed.report_digest != self.report_digest
        {
            return Err(RepairArtifactError::invalid("a repair artifact digest does not match"));
        }
        let rebuilt = rebuild(self, ctx)?;
        let candidates = self.candidates()?;
        let objective = objective_from_name(&self.premises.objective)?;
        let obligations = self.obligations()?;
        let blocked = obligations.iter().any(|o| !o.satisfiable_by_study());
        self.replay_deltas(&rebuilt, blocked, ctx)?;
        let replayed = repair(
            rebuilt.family(),
            &candidates,
            objective,
            RepairLimits {
                search: SearchLimits { operations: stored.operations, depth: stored.depth },
                memory_limit_bytes: effective,
            },
            ctx,
        )
        .map_err(|e| repair_error_to_artifact(&e, true))?;
        if replayed.receipt.stop.as_ref().is_some_and(|r| r.stop == SearchStop::Cancelled) {
            return Err(RepairArtifactError::budget("the replay was cancelled before it finished"));
        }
        let mut again = Self::build(rebuilt.reference(), &candidates, &replayed)?;
        again.premises.limits = stored;
        // The numeric replay cannot derive names; their ordered declaration is sealed
        // in the premises and compared against the independently retained identity.
        again.premises.variable_schema.clone_from(&self.premises.variable_schema);
        first_difference("contract", &again.premises.family, &self.premises.family)?;
        first_difference("objective", &again.premises.objective, &self.premises.objective)?;
        first_difference("candidates", &again.premises.candidates, &self.premises.candidates)?;
        first_difference("contract", &again.premises, &self.premises)?;
        first_difference("data", &again.data, &self.data)?;
        first_difference("obligations", &again.report.obligations, &self.report.obligations)?;
        first_difference("classification", &again.report.outcomes, &self.report.outcomes)?;
        first_difference(
            "classification",
            &again.report.ranked_sufficient,
            &self.report.ranked_sufficient,
        )?;
        first_difference("classification", &again.report.status, &self.report.status)?;
        first_difference("classification", &again.report.outcome, &self.report.outcome)?;
        // A report produced with no memory limit and consumed under a lower one replays under
        // the lower cap; when that cap did not stop the replay, the recorded cap is the stored one.
        if again.report.receipt.memory_limit_bytes < effective
            && replayed.receipt.stop.as_ref().is_none_or(|r| r.stop != SearchStop::Memory)
        {
            again.report.receipt.memory_limit_bytes = effective;
        }
        first_difference("receipt", &again.report.receipt, &self.report.receipt)?;
        Ok(replayed)
    }

    /// Replay every stored subset's family check from its stored hypothetical
    /// delta and require the stored classification.
    fn replay_deltas(
        &self,
        rebuilt: &Rebuilt,
        blocked: bool,
        ctx: &ExecutionContext,
    ) -> Result<(), RepairArtifactError> {
        for outcome in &self.report.outcomes {
            let stored = classification_from_name(&outcome.classification)?;
            let Some(delta) = &outcome.delta else {
                if !matches!(
                    stored,
                    RepairClassification::Invalid | RepairClassification::Unevaluated
                ) {
                    return Err(RepairArtifactError::mismatch(
                        "classification",
                        "a decided subset stores no hypothetical delta",
                    ));
                }
                continue;
            };
            if ctx.cancellation.is_cancelled() {
                return Err(RepairArtifactError::budget("the replay was cancelled"));
            }
            let catalog = EvidenceCatalogWire {
                environments: Vec::new(),
                regimes: delta.clone(),
                bindings: Vec::new(),
                target_sampling: None,
            }
            .to_catalog()
            .map_err(|e| RepairArtifactError::invalid(e.to_string()))?;
            let regimes: Vec<EvidenceRegime> = catalog.regimes.to_vec();
            let verdict = match rebuilt {
                Rebuilt::Transport(family) => family.check_regimes_kernel(regimes, ctx),
                Rebuilt::Backdoor(family) => family.check_regimes(&regimes, ctx),
                Rebuilt::ZTransport(family) => family.check_regimes_kernel(regimes, ctx),
                Rebuilt::FrontDoor(family) => family.check_regimes_kernel(&regimes, ctx),
                Rebuilt::Instrument(family) => family.check_regimes_kernel(&regimes, ctx),
                Rebuilt::Hedge(family) => family.check_regimes_kernel(&regimes, ctx),
                Rebuilt::Sensitivity(family) => family.check_regimes_kernel(&regimes, ctx),
            }
            .map_err(|RepairCancelled| RepairArtifactError::budget("the replay was cancelled"))?;
            if classify_verdict(&verdict, blocked) != stored {
                return Err(RepairArtifactError::mismatch(
                    "classification",
                    format!(
                        "subset [{}] is stored as {} but its stored hypothetical delta replays \
                         differently",
                        outcome.candidates.join(","),
                        outcome.classification
                    ),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod scientific_obligation_tests {
    use super::*;

    #[test]
    fn declared_scientific_coordinates_round_trip_and_tampering_is_refused() {
        let variable = VariableId::from_raw(0);
        let obligation = EvidenceObligation::try_new(EvidenceObligationSpec {
            quantities: std::collections::BTreeMap::from([(
                variable,
                antecedent_contract::ScientificQuantity {
                    variable_id: "schema:y".into(),
                    variable_name: "Outcome".into(),
                    role: antecedent_contract::QuantityRole::Outcome,
                    units: "kg".into(),
                    population_id: "target".into(),
                    regime_id: "observational".into(),
                    horizon: 2,
                    functional_id: "mean".into(),
                    conditioning: vec![],
                    transform_id: "identity".into(),
                },
            )]),
            kind: EvidenceObligationKind::Measure,
            scope: ObligationScope::Horizon { horizon: 2 },
            variables: Arc::from([variable]),
            population: Some(Arc::from("target")),
            regime: ObligationRegime::observational(false),
            reason: Arc::from("measurement owed"),
            required_slots: Arc::from([Arc::from("coordinate:y")]),
            min_additional_samples: None,
            provenance: ObligationProvenance {
                family: Arc::from("support"),
                source: Arc::from("response"),
                proof_step: None,
            },
        })
        .unwrap();
        let bytes = serde_json::to_vec(&obligation_wire(&obligation)).unwrap();
        let mut stored: ObligationWire = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(obligation_from_wire(&stored).unwrap(), obligation);
        stored.quantities[0].1.units = "lb".into();
        assert!(obligation_from_wire(&stored).is_err());
    }

    fn obligation_at(scope: ObligationScope) -> EvidenceObligation {
        let variable = VariableId::from_raw(0);
        EvidenceObligation::try_new(EvidenceObligationSpec {
            quantities: std::collections::BTreeMap::new(),
            kind: EvidenceObligationKind::Measure,
            scope,
            variables: Arc::from([variable]),
            population: Some(Arc::from("target")),
            regime: ObligationRegime::observational(false),
            reason: Arc::from("measurement owed"),
            required_slots: Arc::from([Arc::from("coordinate:y")]),
            min_additional_samples: None,
            provenance: ObligationProvenance {
                family: Arc::from("support"),
                source: Arc::from("response"),
                proof_step: None,
            },
        })
        .unwrap()
    }

    #[test]
    fn a_bound_scope_keeps_its_coordinate_through_the_artifact_and_back() {
        use antecedent_contract::obligation::ObligationCoordinate;
        let quantity = antecedent_contract::ScientificQuantity {
            variable_id: "schema.outcome".into(),
            variable_name: "outcome".into(),
            role: antecedent_contract::QuantityRole::Outcome,
            units: "mg".into(),
            population_id: "adults".into(),
            regime_id: "observational".into(),
            horizon: 3,
            functional_id: "mean".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        };
        let coordinate = ObligationCoordinate::of(&quantity, "step");
        let obligation = obligation_at(ObligationScope::Bound { coordinate });
        let wire = obligation_wire(&obligation);
        // The scope text is the plain label; the coordinate travels in its own section.
        assert_eq!(wire.scope, "bound");
        assert_eq!(wire.horizon, None);
        let stored_coordinate =
            wire.coordinate.as_ref().expect("a bound scope stores its coordinate");
        assert_eq!(stored_coordinate.digest, coordinate.to_hex());
        assert_eq!(stored_coordinate.components.as_ref().map(|c| c.horizon), Some(3));
        let bytes = serde_json::to_vec(&wire).unwrap();
        let stored: ObligationWire = serde_json::from_slice(&bytes).unwrap();
        let decoded = obligation_from_wire(&stored).unwrap();
        assert_eq!(decoded, obligation);
        assert_eq!(decoded.scope, ObligationScope::Bound { coordinate });
        assert_eq!(serde_json::to_vec(&obligation_wire(&decoded)).unwrap(), bytes);

        // Another coordinate is another obligation; a bare or malformed bound scope is
        // refused rather than read as a program scope.
        let mut elsewhere = quantity.clone();
        elsewhere.horizon = 4;
        let other = obligation_at(ObligationScope::Bound {
            coordinate: ObligationCoordinate::of(&elsewhere, "step"),
        });
        assert_ne!(other, obligation);
        let mut bare = stored.clone();
        bare.coordinate = None;
        assert!(obligation_from_wire(&bare).is_err());
        let mut forged = stored.clone();
        forged.coordinate.as_mut().unwrap().components.as_mut().unwrap().horizon = 9;
        assert!(obligation_from_wire(&forged).is_err());
        let mut digest_only = stored.clone();
        digest_only.coordinate.as_mut().unwrap().digest = "abc".into();
        assert!(obligation_from_wire(&digest_only).is_err());
        let mut beside_label = stored.clone();
        beside_label.scope = "program".into();
        assert!(obligation_from_wire(&beside_label).is_err());
        let mut old_text = stored;
        old_text.scope = format!("bound:{}", coordinate.to_hex());
        old_text.coordinate = None;
        assert!(obligation_from_wire(&old_text).is_err());
    }

    #[test]
    fn a_coordinate_known_by_digest_alone_round_trips_without_components() {
        let coordinate = antecedent_contract::obligation::ObligationCoordinate::derived(
            antecedent_core::SemanticDigest::from_bytes([9; 32]),
        );
        let obligation = obligation_at(ObligationScope::Bound { coordinate });
        let wire = obligation_wire(&obligation);
        assert_eq!(wire.coordinate.as_ref().map(|c| c.components.is_none()), Some(true));
        let bytes = serde_json::to_vec(&wire).unwrap();
        let decoded =
            obligation_from_wire(&serde_json::from_slice::<ObligationWire>(&bytes).unwrap())
                .unwrap();
        assert_eq!(decoded.scope, ObligationScope::Bound { coordinate });
    }

    #[test]
    fn scopes_written_before_bound_scopes_decode_and_re_encode_to_the_same_bytes() {
        for scope in [
            ObligationScope::Program,
            ObligationScope::Factor,
            ObligationScope::Atom,
            ObligationScope::Horizon { horizon: 0 },
        ] {
            let obligation = obligation_at(scope);
            let bytes = serde_json::to_vec(&obligation_wire(&obligation)).unwrap();
            let stored: ObligationWire = serde_json::from_slice(&bytes).unwrap();
            assert!(!stored.scope.contains(':'));
            // No coordinate section is written: the bytes carry no such key (a slot named
            // `coordinate:y` is a value, not a key).
            assert!(stored.coordinate.is_none());
            assert!(!String::from_utf8(bytes.clone()).unwrap().contains("\"coordinate\":"));
            let decoded = obligation_from_wire(&stored).unwrap();
            assert_eq!(decoded.scope, scope);
            assert_eq!(serde_json::to_vec(&obligation_wire(&decoded)).unwrap(), bytes);
        }
    }
}

#[cfg(test)]
mod retained_tests {
    use super::{RepairReadLimits, RepairReportArtifact};
    use crate::retained_test_support::{other_artifact, refused_as_not_retained, same_outcome};
    use antecedent_io_core::RetainedArtifactIdentity;

    #[test]
    fn repair_artifact_expecting_binds_the_retained_bytes() {
        let bytes = b"not an artifact".to_vec();
        let retained = RetainedArtifactIdentity::of_bytes(&bytes);
        same_outcome(
            &RepairReportArtifact::from_bytes(&bytes),
            &RepairReportArtifact::from_bytes_expecting(&bytes, &retained),
        );
        refused_as_not_retained(&RepairReportArtifact::from_bytes_expecting(
            &bytes,
            &other_artifact(),
        ));
        same_outcome(
            &RepairReportArtifact::from_bytes_with_limits(&bytes, RepairReadLimits::default()),
            &RepairReportArtifact::from_bytes_with_limits_expecting(
                &bytes,
                RepairReadLimits::default(),
                &retained,
            ),
        );
        refused_as_not_retained(&RepairReportArtifact::from_bytes_with_limits_expecting(
            &bytes,
            RepairReadLimits::default(),
            &other_artifact(),
        ));
    }

    #[test]
    fn repair_artifact_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes() {
        let bytes = b"not an artifact".to_vec();
        let _retained = RetainedArtifactIdentity::of_bytes(&bytes);
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        refused_as_not_retained(&RepairReportArtifact::from_bytes_expecting_within(
            &bytes,
            &other_artifact(),
            &ctx,
        ));
    }
}

#[cfg(test)]
mod rebuild_identity_tests {
    use std::sync::Arc;

    use antecedent_contract::{ObligationKind, ObligationRecord, ObligationScope};
    use antecedent_core::assumption::{AssumptionSource, AssumptionStatus};
    use antecedent_core::{ExecutionContext, SearchLimits, VariableId};
    use antecedent_graph::{Dag, DenseNodeId};

    use super::{RepairReportArtifact, rebuild};
    use crate::RepairFamilyRef;
    use crate::repair::{
        BackdoorRepairFamily, RepairFamily, RepairLimits, RepairObjective, repair,
    };
    use crate::study_candidate::{
        DurableStudyCandidate, StudyCostDeclaration, StudyKind, UnitRules,
    };

    fn study() -> DurableStudyCandidate {
        DurableStudyCandidate {
            label: "increase".into(),
            kind: StudyKind::SampleIncrease,
            population: "pop".into(),
            interventions: Arc::from([]),
            measured: Arc::from([]),
            joint_measurement: false,
            sample_size: 20,
            recruitment: "listed".into(),
            timing: "one wave".into(),
            unit_rules: UnitRules {
                unit: "person".into(),
                cluster: None,
                whole_cluster_sampling: false,
            },
            cost: StudyCostDeclaration { units: 1, unit_label: "usd".into(), sample_budget: 20 },
            feasible: true,
            feasibility_notes: Arc::from([]),
            expected_evidence: Arc::from([]),
            external_provider: None,
        }
    }

    fn dag() -> Dag {
        let mut dag = Dag::with_variables(3);
        for (from, to) in [(0, 1), (2, 0), (2, 1)] {
            dag.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        dag
    }

    /// `rebuild` restores the family, including an unresolved assumption obligation.
    #[test]
    fn rebuild_reproduces_the_stored_family() {
        let record = ObligationRecord::new(
            "assume:positivity",
            ObligationScope::Program,
            AssumptionSource::UserDeclared,
            ObligationKind::CheckNotRun,
            AssumptionStatus::Declared,
            "positivity of treatment given the adjustment set",
        );
        let family = BackdoorRepairFamily::try_new(
            dag(),
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            "pop",
            [VariableId::from_raw(0), VariableId::from_raw(1)],
            &[record],
        )
        .unwrap();
        let candidate = study();
        let ctx = ExecutionContext::for_tests(1);
        let limits = RepairLimits {
            search: SearchLimits { operations: 1000, depth: 2 },
            memory_limit_bytes: 16 * 1024 * 1024,
        };
        let report = repair(
            &family,
            std::slice::from_ref(&candidate),
            RepairObjective::MinimizeCost,
            limits,
            &ctx,
        )
        .unwrap();
        let artifact =
            RepairReportArtifact::build(RepairFamilyRef::Backdoor(&family), &[candidate], &report)
                .unwrap();
        let rebuilt = rebuild(&artifact, &ctx).unwrap();
        assert_eq!(rebuilt.family().family_id(), family.family_id());
        assert_eq!(rebuilt.family().unresolved_obligations(), family.unresolved_obligations());
    }
}
