//! Failure snapshots and evidence-arrival checks for bounded z-transport.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod snapshot;

pub use snapshot::{
    ZTransportFailureSnapshot, ZTransportFailureSnapshotWire, ZTransportFailureStatus,
    snapshot_z_transport_failure,
};

use std::{collections::BTreeSet, sync::Arc};

use antecedent_core::{
    EvidenceCatalog, EvidenceCatalogDelta, EvidenceKind, ExecutionContext, IdentityDomain,
    RegimeKind,
};
use antecedent_graph::SelectionDiagram;
use antecedent_identify::{
    BoundZTransportFunctional, ClassicalTransportQuery, ClassicalTransportResult,
    IdentificationBudget, IdentificationError, SidLimits, ZTransportDecision, ZTransportDerivation,
    ZTransportLimitsReceipt, ZTransportObstruction, ZTransportObstructionRecord,
    ZTransportProofInspection, ZTransportQuery, ZTransportResult, bind_z_transport_catalog,
    decide_z_transport_with_catalog, identify_classical_transport, identify_z_transport_reporting,
    validate_z_experiment_family,
};
pub use antecedent_io_core::transport_query_wire::ZTransportQueryWire;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::plan_common::same_vars;
use crate::{CandidateDesign, TransportEvidenceCandidate};

/// A proposal tied to one failed snapshot and one candidate delta.
#[derive(Clone, Debug)]
pub struct ZTransportProposal {
    pub(crate) candidate: TransportEvidenceCandidate,
    pub(crate) snapshot: Arc<ZTransportFailureSnapshot>,
    pub(crate) derivation: Arc<ZTransportDerivation>,
    pub(crate) checked_preview: BoundZTransportFunctional,
}

/// Portable proposal proof, study action, and original failure binding.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZTransportProposalWire {
    /// Wire schema version.
    pub version: u32,
    /// Exact failure that led to the proposal.
    pub snapshot: ZTransportFailureSnapshotWire,
    /// Stable candidate ID and action.
    pub candidate_id: String,
    /// Candidate action description.
    pub design: crate::transport_planner::CandidateDesignRecord,
    /// Declared cost and feasibility premises.
    pub cost: crate::DesignCost,
    /// Recruitment and sampling premise.
    pub recruitment_sampling: String,
    /// Feasibility conditions.
    pub feasibility_constraints: Vec<String>,
    /// Proposed evidence regimes; never available by themselves.
    pub delta: antecedent_io_core::transport_catalog_wire::EvidenceCatalogDeltaWire,
    /// Checked proof premises.
    pub proof: antecedent_identify::ZTransportDerivationRecord,
    /// Expression arena independently replayed with the proof.
    pub arena: antecedent_io_core::ExprArenaWire,
}

/// Result for evidence arriving from the proposed study.
#[derive(Clone, Debug)]
pub struct ZTransportArrival {
    /// Functional bound against the actual, available catalog.
    pub functional: BoundZTransportFunctional,
    /// Identity of the provider snapshot that supplied the actual evidence.
    pub provider_snapshot: Arc<str>,
}

/// One candidate's result when planning from a frozen z-transport failure.
#[derive(Clone, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "public outcome enum; boxing the proposal would change its public API"
)]
pub enum ZTransportCandidateOutcome {
    /// Hypothetical catalog binds a checked formula.
    VerifiedSufficient(ZTransportProposal),
    /// Candidate action or evidence does not satisfy the frozen request.
    Rejected {
        /// Why this declared action or evidence could not yield a checked result.
        reason: Arc<str>,
    },
}

/// Candidate assessment in declared order.
#[derive(Clone, Debug)]
pub struct ZTransportCandidateAssessment {
    /// Stable candidate identity.
    pub id: Arc<str>,
    /// Declared candidate cost.
    pub cost: crate::DesignCost,
    /// Checked sufficiency outcome.
    pub outcome: ZTransportCandidateOutcome,
}

/// Finite candidate universe and computational limit for a z-transport plan.
#[derive(Clone, Debug)]
pub struct ZTransportPlanSpec {
    /// All feasible candidates considered by this plan, in declared order.
    pub candidates: Vec<TransportEvidenceCandidate>,
    /// Maximum number of candidates to evaluate. Remaining items stay unevaluated.
    pub max_evaluated: usize,
    /// Identification search limits carried with the plan specification.
    /// Planning binds the formula frozen in the snapshot to each hypothetical
    /// catalog without searching again, so these limits do not change which
    /// candidates are sufficient; the search itself ran under the limits given
    /// to [`snapshot_z_transport_failure`].
    pub identification_limits: SidLimits,
}

/// Candidate results, verified sufficient IDs sorted by cost then ID, and the
/// budget receipt naming what was and was not evaluated.
#[derive(Clone, Debug)]
pub struct ZTransportPlanResult {
    /// Assessments for evaluated candidates, in input order.
    pub assessments: Vec<ZTransportCandidateAssessment>,
    /// IDs for proposals that produced a checked and bound formula.
    pub ranked_sufficient: Vec<Arc<str>>,
    /// Number of candidates in the declared universe.
    pub candidate_universe_size: usize,
    /// The configured maximum candidate evaluations.
    pub search_limit: usize,
    /// Candidate IDs that were evaluated, in input order.
    pub evaluated: Vec<Arc<str>>,
    /// Candidate IDs beyond the evaluation budget, in input order.
    pub unevaluated: Vec<Arc<str>>,
}

impl ZTransportPlanResult {
    /// True when some declared candidates were not evaluated.
    #[must_use]
    pub fn truncated(&self) -> bool {
        !self.unevaluated.is_empty()
    }
}

/// z-transport planning and arrival validation failures.
#[derive(Debug, Error)]
pub enum ZTransportPlanningError {
    /// Mismatch between declared action, delta, snapshot, or supplied evidence.
    #[error("invalid z-transport planning input: {0}")]
    Invalid(String),
    /// A snapshot or proposal wire of a version this reader does not accept.
    #[error("unsupported z-transport planning wire version {version}")]
    UnsupportedVersion {
        /// Observed version.
        version: u32,
    },
    /// A stored digest does not match the recomputed premises.
    #[error("z-transport planning digest mismatch")]
    DigestMismatch,
    /// The plan specification is malformed.
    #[error("invalid z-transport plan specification: {0}")]
    InvalidSpec(&'static str),
    /// Failed wire conversion.
    #[error(transparent)]
    Io(#[from] antecedent_io_core::IoError),
    /// Failed structural identification or provider binding.
    #[error(transparent)]
    Identification(#[from] antecedent_identify::IdentificationError),
    /// Invalid catalog delta.
    #[error(transparent)]
    Catalog(#[from] antecedent_core::QueryError),
}

fn target_joint_observational_law(
    diagram: &SelectionDiagram,
    query: &ZTransportQuery,
    catalog: &EvidenceCatalog,
) -> bool {
    let observed = diagram
        .causal_graph()
        .nodes()
        .iter()
        .filter_map(|node| match node {
            antecedent_graph::NodeRef::Static(variable) => Some(*variable),
            _ => None,
        })
        .collect::<Vec<_>>();
    catalog.regimes.iter().any(|regime| {
        regime.population.as_ref() == query.target.as_ref()
            && regime.kind == RegimeKind::Observational
            && regime.evidence_kind == EvidenceKind::Available
            && regime.interventions.is_empty()
            && regime.intervention_values.is_empty()
            && regime.conditioned_on.is_empty()
            && regime.distribution == antecedent_core::DistributionAvailability::Joint
            && observed.iter().all(|v| regime.measured.contains(v))
            && catalog.bindings.iter().any(|binding| binding.regime == regime.id)
    })
}

/// Verify that a candidate is feasible and its delta matches the declared action.
///
/// # Errors
/// An empty identity, an invalid cost, an empty delta, or a proposed regime the
/// declared action cannot produce.
#[cfg(test)]
pub(crate) fn validate_z_transport_candidate(
    snapshot: &ZTransportFailureSnapshot,
    candidate: &TransportEvidenceCandidate,
) -> Result<(), ZTransportPlanningError> {
    validated_preview(snapshot, candidate).map(drop)
}

/// [`validate_z_transport_candidate`], returning the previewed catalog so the
/// structural check that follows does not preview the delta a second time.
fn validated_preview(
    snapshot: &ZTransportFailureSnapshot,
    candidate: &TransportEvidenceCandidate,
) -> Result<EvidenceCatalog, ZTransportPlanningError> {
    if candidate.id.trim().is_empty()
        || candidate.recruitment_sampling.trim().is_empty()
        || !candidate.cost.amount.is_finite()
        || candidate.cost.amount < 0.0
        || candidate.delta.proposed_regimes.is_empty()
    {
        return Err(ZTransportPlanningError::Invalid(
            "candidate identity, cost, or delta is invalid".into(),
        ));
    }
    let preview = candidate.delta.preview_catalog(&snapshot.catalog)?;
    for regime in candidate.delta.proposed_regimes.iter() {
        let matches = match &candidate.design {
            CandidateDesign::Intervene(plan) => {
                regime.kind == RegimeKind::Experimental
                    && same_vars(&plan.targets, &regime.interventions)
            }
            CandidateDesign::Measure(plan) => {
                regime.kind == RegimeKind::Observational
                    && regime.interventions.is_empty()
                    && same_vars(&plan.variables, &regime.measured)
            }
            _ => false,
        };
        // Experiments run in the source. A recursive formula may also cite the
        // target's observational joint, so a measurement may be proposed in
        // either population; binding decides whether it supplies a cited law.
        let population_ok = regime.population.as_ref() == snapshot.query.source.as_ref()
            || (regime.kind == RegimeKind::Observational
                && regime.population.as_ref() == snapshot.query.target.as_ref());
        if !matches
            || !population_ok
            || regime.evidence_kind != EvidenceKind::Proposed
            || !regime.conditioned_on.is_empty()
            || regime.distribution != antecedent_core::DistributionAvailability::Joint
            || !valid_intervention_values(&snapshot.catalog, regime)
        {
            return Err(ZTransportPlanningError::Invalid(format!(
                "candidate action cannot produce proposed regime {}",
                regime.id.raw()
            )));
        }
    }
    Ok(preview)
}

fn valid_intervention_values(
    catalog: &EvidenceCatalog,
    regime: &antecedent_core::EvidenceRegime,
) -> bool {
    crate::plan_common::valid_intervention_values(catalog, regime)
}

/// Check candidate sufficiency on an isolated hypothetical catalog, reusing
/// the formula identified when the failure was snapshotted.
///
/// # Errors
/// A snapshot that is not a missing-evidence failure, an invalid candidate, or
/// a formula the hypothetical catalog does not bind.
pub(crate) fn propose_z_transport_evidence(
    snapshot: &Arc<ZTransportFailureSnapshot>,
    candidate: &TransportEvidenceCandidate,
) -> Result<ZTransportProposal, ZTransportPlanningError> {
    if snapshot.status != ZTransportFailureStatus::MissingEvidence {
        return Err(ZTransportPlanningError::Invalid(
            "evidence planning requires a missing-evidence failure snapshot".into(),
        ));
    }
    let preview = validated_preview(snapshot, candidate)?;
    let Some(derivation) = snapshot.derivation.as_ref() else {
        return Err(ZTransportPlanningError::Invalid(
            "snapshot query has no checked positive formula".into(),
        ));
    };
    let preview = hypothetical_catalog(&preview, &candidate.delta)?;
    let checked_preview =
        bind_z_transport_catalog(&snapshot.diagram, &snapshot.query, derivation, &preview)?;
    Ok(ZTransportProposal {
        candidate: candidate.clone(),
        snapshot: Arc::clone(snapshot),
        derivation: Arc::clone(derivation),
        checked_preview,
    })
}

/// Evaluate up to `spec.max_evaluated` candidates against the frozen failure
/// and rank only checked proposals. The receipt names every candidate that was
/// and was not evaluated.
///
/// # Errors
/// A zero evaluation budget, or cancellation before the plan completes.
pub fn plan_z_transport_evidence(
    snapshot: &Arc<ZTransportFailureSnapshot>,
    spec: &ZTransportPlanSpec,
    ctx: &ExecutionContext,
) -> Result<ZTransportPlanResult, ZTransportPlanningError> {
    if spec.max_evaluated == 0 {
        return Err(ZTransportPlanningError::InvalidSpec(
            "max_evaluated must be greater than zero",
        ));
    }
    let count = spec.max_evaluated.min(spec.candidates.len());
    let mut ids = BTreeSet::new();
    let mut assessments = Vec::with_capacity(count);
    for candidate in spec.candidates.iter().take(count) {
        if ctx.cancellation.is_cancelled() {
            return Err(IdentificationError::Cancelled.into());
        }
        let outcome = if ids.insert(candidate.id.clone()) {
            match propose_z_transport_evidence(snapshot, candidate) {
                Ok(proposal) => ZTransportCandidateOutcome::VerifiedSufficient(proposal),
                Err(error) => {
                    ZTransportCandidateOutcome::Rejected { reason: Arc::from(error.to_string()) }
                }
            }
        } else {
            ZTransportCandidateOutcome::Rejected { reason: Arc::from("duplicate candidate ID") }
        };
        assessments.push(ZTransportCandidateAssessment {
            id: Arc::clone(&candidate.id),
            cost: candidate.cost,
            outcome,
        });
    }
    let mut ranked = assessments
        .iter()
        .filter_map(|assessment| {
            matches!(assessment.outcome, ZTransportCandidateOutcome::VerifiedSufficient(_))
                .then_some((assessment.cost, Arc::clone(&assessment.id)))
        })
        .collect::<Vec<_>>();
    ranked.sort_by(|a, b| {
        a.0.amount
            .total_cmp(&b.0.amount)
            .then_with(|| a.0.sample_budget.cmp(&b.0.sample_budget))
            .then_with(|| a.1.cmp(&b.1))
    });
    Ok(ZTransportPlanResult {
        ranked_sufficient: ranked.into_iter().map(|entry| entry.1).collect(),
        candidate_universe_size: spec.candidates.len(),
        search_limit: spec.max_evaluated,
        evaluated: assessments.iter().map(|assessment| Arc::clone(&assessment.id)).collect(),
        unevaluated: spec.candidates.iter().skip(count).map(|c| Arc::clone(&c.id)).collect(),
        assessments,
    })
}

impl ZTransportProposal {
    /// Checked formula available only in the hypothetical preview.
    #[must_use]
    pub const fn checked_preview(&self) -> &BoundZTransportFunctional {
        &self.checked_preview
    }

    /// Serialize the snapshot, study delta, and checked proof for portable replay.
    ///
    /// # Errors
    /// Snapshot or arena encoding failure.
    pub fn to_wire(&self) -> Result<ZTransportProposalWire, ZTransportPlanningError> {
        Ok(ZTransportProposalWire {
            version: 1,
            snapshot: self.snapshot.to_wire()?,
            candidate_id: self.candidate.id.to_string(),
            design: crate::transport_planner::candidate_design_record(&self.candidate.design),
            cost: self.candidate.cost,
            recruitment_sampling: self.candidate.recruitment_sampling.to_string(),
            feasibility_constraints: self
                .candidate
                .feasibility_constraints
                .iter()
                .map(ToString::to_string)
                .collect(),
            delta: antecedent_io_core::transport_catalog_wire::EvidenceCatalogDeltaWire::from_delta(
                &self.candidate.delta,
            ),
            proof: self.derivation.to_record(),
            arena: antecedent_io_core::expr_arena_to_wire(self.derivation.arena())?,
        })
    }

    /// Recheck snapshot binding and the hypothetical formula.
    ///
    /// # Errors
    /// A changed snapshot identity, an invalid candidate, or a formula the
    /// hypothetical catalog no longer binds.
    pub fn replay(&self) -> Result<(), ZTransportPlanningError> {
        if catalog_digest(&self.snapshot.catalog)? != self.snapshot.catalog_digest
            || graph_digest(&self.snapshot.diagram)? != self.snapshot.graph_digest
        {
            return Err(ZTransportPlanningError::DigestMismatch);
        }
        let preview = validated_preview(&self.snapshot, &self.candidate)?;
        bind_z_transport_catalog(
            &self.snapshot.diagram,
            &self.snapshot.query,
            &self.derivation,
            &hypothetical_catalog(&preview, &self.candidate.delta)?,
        )?;
        Ok(())
    }

    /// Bind the checked formula after evidence arrives in a real available catalog.
    ///
    /// # Errors
    /// A failed replay, a catalog that does not preserve the base, a proposed
    /// regime that arrived changed or unbound, or a provider snapshot that does
    /// not bind every arriving regime.
    pub fn receive(
        &self,
        actual_catalog: &EvidenceCatalog,
        provider_snapshot: impl Into<Arc<str>>,
    ) -> Result<ZTransportArrival, ZTransportPlanningError> {
        self.replay()?;
        actual_catalog.validate().map_err(|e| ZTransportPlanningError::Invalid(e.to_string()))?;
        validate_base_preserved(&self.snapshot.catalog, actual_catalog)?;
        validate_actual_delta(&self.candidate.delta, actual_catalog)?;
        let provider_snapshot = provider_snapshot.into();
        if provider_snapshot.trim().is_empty()
            || !self.candidate.delta.proposed_regimes.iter().all(|regime| {
                actual_catalog.bindings.iter().any(|binding| {
                    binding.regime == regime.id
                        && binding.snapshot_identity.as_ref() == provider_snapshot.as_ref()
                })
            })
        {
            return Err(ZTransportPlanningError::Invalid(
                "provider snapshot does not bind every arriving proposed regime".into(),
            ));
        }
        let functional = bind_z_transport_catalog(
            &self.snapshot.diagram,
            &self.snapshot.query,
            &self.derivation,
            actual_catalog,
        )?;
        Ok(ZTransportArrival { functional, provider_snapshot })
    }
}

impl ZTransportProposalWire {
    /// Restore and recheck a portable proposal against its frozen failure under
    /// the caller's identification limits and execution context.
    ///
    /// # Errors
    /// An unsupported version, a snapshot that does not replay, an invalid
    /// candidate, or a proof that does not verify or bind.
    pub fn replay(
        &self,
        limits: SidLimits,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportProposal, ZTransportPlanningError> {
        if self.version != 1 {
            return Err(ZTransportPlanningError::UnsupportedVersion { version: self.version });
        }
        let snapshot = Arc::new(ZTransportFailureSnapshot::from_wire(&self.snapshot, limits, ctx)?);
        let delta = self.delta.to_delta(&snapshot.catalog)?;
        let design = match self.design.kind.as_str() {
            "intervene" => CandidateDesign::Intervene(crate::ExperimentPlan {
                targets: self
                    .design
                    .identities
                    .iter()
                    .copied()
                    .map(antecedent_core::VariableId::from_raw)
                    .collect::<Vec<_>>()
                    .into(),
                cost: self.cost,
                tag: self.design.tag,
            }),
            "measure" => CandidateDesign::Measure(crate::MeasurementPlan {
                variables: self
                    .design
                    .identities
                    .iter()
                    .copied()
                    .map(antecedent_core::VariableId::from_raw)
                    .collect::<Vec<_>>()
                    .into(),
                cost: self.cost,
                tag: self.design.tag,
            }),
            _ => {
                return Err(ZTransportPlanningError::Invalid("unsupported proposal action".into()));
            }
        };
        let candidate = TransportEvidenceCandidate {
            id: Arc::from(self.candidate_id.as_str()),
            delta,
            design,
            recruitment_sampling: Arc::from(self.recruitment_sampling.as_str()),
            feasibility_constraints: self
                .feasibility_constraints
                .iter()
                .map(|v| Arc::<str>::from(v.as_str()))
                .collect::<Vec<_>>()
                .into(),
            cost: self.cost,
        };
        let preview = validated_preview(&snapshot, &candidate)?;
        let arena = antecedent_io_core::expr_arena_from_wire(&self.arena)?;
        let derivation = Arc::new(antecedent_identify::ZTransportDerivation::from_record_checked(
            &snapshot.diagram,
            &snapshot.query,
            &self.proof,
            arena,
            limits,
            ctx,
        )?);
        let preview = hypothetical_catalog(&preview, &candidate.delta)?;
        let checked_preview =
            bind_z_transport_catalog(&snapshot.diagram, &snapshot.query, &derivation, &preview)?;
        Ok(ZTransportProposal { candidate, snapshot, derivation, checked_preview })
    }
}

fn validate_actual_delta(
    delta: &EvidenceCatalogDelta,
    actual: &EvidenceCatalog,
) -> Result<(), ZTransportPlanningError> {
    crate::plan_common::validate_actual_delta(delta, actual)
        .map_err(ZTransportPlanningError::Invalid)
}

/// Add isolated placeholder provider bindings to an already previewed catalog
/// so structural planning can check whether a proposed law would satisfy the
/// formula. These identities never leave a proposal as available evidence and
/// are replaced by actual bindings during arrival.
fn hypothetical_catalog(
    preview: &EvidenceCatalog,
    delta: &EvidenceCatalogDelta,
) -> Result<EvidenceCatalog, ZTransportPlanningError> {
    Ok(delta.with_placeholder_bindings(preview)?)
}

fn validate_base_preserved(
    base: &EvidenceCatalog,
    actual: &EvidenceCatalog,
) -> Result<(), ZTransportPlanningError> {
    crate::plan_common::validate_base_preserved(base, actual)
        .map_err(ZTransportPlanningError::Invalid)
}

fn ids(values: &[antecedent_core::VariableId]) -> Vec<u32> {
    values.iter().map(|v| v.raw()).collect()
}
fn catalog_digest(catalog: &EvidenceCatalog) -> Result<String, ZTransportPlanningError> {
    let canonical =
        catalog.canonicalized().map_err(|e| ZTransportPlanningError::Invalid(e.to_string()))?;
    let wire =
        antecedent_io_core::transport_catalog_wire::EvidenceCatalogWire::from_catalog(&canonical);
    Ok(antecedent_io_core::digest_hex(IdentityDomain::Identification, &wire)?)
}
/// Digest of the graph with sorted edge lists and sorted selection targets, so
/// an equal diagram built in another insertion order has the same identity.
///
/// The snapshot stores the graph as a wire indexed by dense node, which names a
/// variable only when dense node `i` is `Static(i)`. A diagram in any other
/// layout is refused rather than digested: its wire would share the digest of a
/// different graph over other variables.
fn graph_digest(diagram: &SelectionDiagram) -> Result<String, ZTransportPlanningError> {
    if diagram.causal_graph().nodes().iter().enumerate().any(|(index, node)| {
        *node
            != antecedent_core::NodeRef::Static(antecedent_core::VariableId::from_raw(
                u32::try_from(index).unwrap_or(u32::MAX),
            ))
    }) {
        return Err(ZTransportPlanningError::Invalid(
            "a stored z-transport snapshot needs a selection diagram whose node i is variable i"
                .into(),
        ));
    }
    let mut wire = antecedent_io_core::admg_to_wire(diagram.causal_graph())?;
    wire.directed = antecedent_core::canonical_order::set(std::mem::take(&mut wire.directed));
    wire.bidirected = antecedent_core::canonical_order::set(std::mem::take(&mut wire.bidirected));
    let selections = antecedent_core::canonical_order::set(ids(diagram.selection_targets()));
    Ok(antecedent_io_core::digest_hex(IdentityDomain::Identification, &(wire, selections))?)
}

fn failure_snapshot_digest(
    wire: &ZTransportFailureSnapshotWire,
) -> Result<String, ZTransportPlanningError> {
    let mut graph = wire.graph.clone();
    graph.directed =
        antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.directed));
    graph.bidirected =
        antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.bidirected));
    let selections = antecedent_core::canonical_order::multiset(wire.selection_targets.clone());
    let catalog = antecedent_io_core::transport_catalog_wire::EvidenceCatalogWire {
        environments: antecedent_core::canonical_order::ordered(wire.catalog.environments.clone()),
        regimes: antecedent_core::canonical_order::ordered(wire.catalog.regimes.clone()),
        bindings: antecedent_core::canonical_order::ordered(wire.catalog.bindings.clone()),
        target_sampling: wire.catalog.target_sampling.clone(),
    };
    let obligations = antecedent_core::canonical_order::ordered(wire.obligations.clone());
    Ok(antecedent_io_core::digest_hex(
        IdentityDomain::Claim,
        &(
            wire.version,
            &wire.query,
            &graph,
            &selections,
            &catalog,
            &wire.status,
            &obligations,
            &wire.catalog_digest,
            &wire.graph_digest,
        ),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_core::{
        DependenceGroup, DistributionAvailability, Environment, EvidenceRegime,
        InterventionAssignment, RegimeBinding, RegimeId, RegimeKind, SamplingDesign, Value,
        VariableCoordinate, VariableDomain, VariableId,
    };
    use antecedent_graph::{Admg, DenseNodeId};

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(0)
    }

    fn snapshot(
        diagram: &SelectionDiagram,
        query: &ZTransportQuery,
        catalog: &EvidenceCatalog,
    ) -> ZTransportFailureSnapshot {
        snapshot_z_transport_failure(diagram, query, catalog, SidLimits::default(), &ctx()).unwrap()
    }

    #[test]
    fn line11_obstruction_is_structural_with_or_without_the_experiment_family() {
        let mut graph = Admg::with_variables(3);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let diagram =
            SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([VariableId::from_raw(1)]))
                .unwrap();
        let query = ZTransportQuery {
            outcomes: Arc::from([VariableId::from_raw(1)]),
            treatments: Arc::from([VariableId::from_raw(0)]),
            controllable: Arc::from([VariableId::from_raw(2)]),
            experiment_assignment: Arc::from([InterventionAssignment {
                variable: VariableId::from_raw(2),
                value: Value::Bool(false),
            }]),
            source: Arc::from("source"),
            target: Arc::from("target"),
        };
        let coords = (0..3)
            .map(|raw| VariableCoordinate {
                variable: VariableId::from_raw(raw),
                domain: VariableDomain::Binary,
                unit: None,
            })
            .collect::<Vec<_>>();
        let source =
            Environment::try_new("source", coords.clone(), Arc::<[VariableId]>::from([])).unwrap();
        let target = Environment::try_new("target", coords, Arc::<[VariableId]>::from([])).unwrap();
        let regimes = (0..3)
            .map(|raw| {
                let intervention = if raw == 0 { vec![] } else { vec![VariableId::from_raw(2)] };
                let values = if raw == 0 {
                    vec![]
                } else {
                    vec![InterventionAssignment {
                        variable: VariableId::from_raw(2),
                        value: Value::Bool(raw == 2),
                    }]
                };
                EvidenceRegime::try_new(
                    RegimeId::from_raw(raw),
                    if raw == 0 { RegimeKind::Observational } else { RegimeKind::Experimental },
                    EvidenceKind::Available,
                    intervention,
                    values,
                    [VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2)],
                    if raw == 0 { "target" } else { "source" },
                    DistributionAvailability::Joint,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let bindings = (0..3)
            .map(|raw| RegimeBinding {
                dataset_identity: None,
                regime: RegimeId::from_raw(raw),
                snapshot_identity: Arc::from(format!("obstruction-{raw}")),
                schema_names: Arc::from([]),
                sampling: SamplingDesign::Independent,
                weights: None,
                dependence: DependenceGroup::IndependentStudies,
            })
            .collect::<Vec<_>>();
        let complete = EvidenceCatalog::try_new([source, target], regimes, bindings, None).unwrap();
        let checked = snapshot(&diagram, &query, &complete);
        assert_eq!(checked.status(), &ZTransportFailureStatus::ProofObstruction);
        let wire = checked.to_wire().unwrap();
        assert!(wire.z_obstruction.is_some());
        assert!(wire.obstruction.is_none());
        ZTransportFailureSnapshot::from_wire(&wire, SidLimits::default(), &ctx()).unwrap();

        let mut incomplete = complete;
        incomplete.regimes = incomplete.regimes[..2].to_vec().into();
        incomplete.bindings = incomplete.bindings[..2].to_vec().into();
        let unresolved = snapshot(&diagram, &query, &incomplete);
        assert_eq!(unresolved.status(), &ZTransportFailureStatus::ProofObstruction);
        assert!(unresolved.to_wire().unwrap().z_obstruction.is_some());
    }

    #[test]
    #[allow(clippy::too_many_lines, reason = "a table-driven case list or fixture-heavy check")]
    fn proof_obstruction_snapshots_are_structural_survive_replay_and_reject_tampering() {
        // line 11 obstruction is structural with or without the experiment family
        {
            let mut graph = Admg::with_variables(3);
            graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
            graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
            let diagram = SelectionDiagram::try_new(
                graph,
                Arc::<[VariableId]>::from([VariableId::from_raw(1)]),
            )
            .unwrap();
            let query = ZTransportQuery {
                outcomes: Arc::from([VariableId::from_raw(1)]),
                treatments: Arc::from([VariableId::from_raw(0)]),
                controllable: Arc::from([VariableId::from_raw(2)]),
                experiment_assignment: Arc::from([InterventionAssignment {
                    variable: VariableId::from_raw(2),
                    value: Value::Bool(false),
                }]),
                source: Arc::from("source"),
                target: Arc::from("target"),
            };
            let coords = (0..3)
                .map(|raw| VariableCoordinate {
                    variable: VariableId::from_raw(raw),
                    domain: VariableDomain::Binary,
                    unit: None,
                })
                .collect::<Vec<_>>();
            let source =
                Environment::try_new("source", coords.clone(), Arc::<[VariableId]>::from([]))
                    .unwrap();
            let target =
                Environment::try_new("target", coords, Arc::<[VariableId]>::from([])).unwrap();
            let regimes = (0..3)
                .map(|raw| {
                    let intervention =
                        if raw == 0 { vec![] } else { vec![VariableId::from_raw(2)] };
                    let values = if raw == 0 {
                        vec![]
                    } else {
                        vec![InterventionAssignment {
                            variable: VariableId::from_raw(2),
                            value: Value::Bool(raw == 2),
                        }]
                    };
                    EvidenceRegime::try_new(
                        RegimeId::from_raw(raw),
                        if raw == 0 { RegimeKind::Observational } else { RegimeKind::Experimental },
                        EvidenceKind::Available,
                        intervention,
                        values,
                        [VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2)],
                        if raw == 0 { "target" } else { "source" },
                        DistributionAvailability::Joint,
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            let bindings = (0..3)
                .map(|raw| RegimeBinding {
                    dataset_identity: None,
                    regime: RegimeId::from_raw(raw),
                    snapshot_identity: Arc::from(format!("obstruction-{raw}")),
                    schema_names: Arc::from([]),
                    sampling: SamplingDesign::Independent,
                    weights: None,
                    dependence: DependenceGroup::IndependentStudies,
                })
                .collect::<Vec<_>>();
            let complete =
                EvidenceCatalog::try_new([source, target], regimes, bindings, None).unwrap();
            let checked = snapshot(&diagram, &query, &complete);
            assert_eq!(checked.status(), &ZTransportFailureStatus::ProofObstruction);
            let wire = checked.to_wire().unwrap();
            assert!(wire.z_obstruction.is_some());
            assert!(wire.obstruction.is_none());
            ZTransportFailureSnapshot::from_wire(&wire, SidLimits::default(), &ctx()).unwrap();

            let mut incomplete = complete;
            incomplete.regimes = incomplete.regimes[..2].to_vec().into();
            incomplete.bindings = incomplete.bindings[..2].to_vec().into();
            let unresolved = snapshot(&diagram, &query, &incomplete);
            assert_eq!(unresolved.status(), &ZTransportFailureStatus::ProofObstruction);
            assert!(unresolved.to_wire().unwrap().z_obstruction.is_some());
        }

        // restricted family obstruction survives snapshot replay and rejects tampering
        {
            let mut graph = Admg::with_variables(3);
            graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
            graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
            let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
            let query = ZTransportQuery {
                outcomes: Arc::from([VariableId::from_raw(1)]),
                treatments: Arc::from([VariableId::from_raw(0)]),
                controllable: Arc::from([VariableId::from_raw(2)]),
                experiment_assignment: Arc::from([]),
                source: Arc::from("source"),
                target: Arc::from("target"),
            };
            let variables = (0..3)
                .map(|raw| VariableCoordinate {
                    variable: VariableId::from_raw(raw),
                    domain: VariableDomain::Binary,
                    unit: None,
                })
                .collect::<Vec<_>>();
            let environments = [
                Environment::try_new("source", variables.clone(), []).unwrap(),
                Environment::try_new("target", variables, []).unwrap(),
            ];
            let measured: Vec<_> = (0..3).map(VariableId::from_raw).collect();
            let regimes = (0..3)
                .map(|raw| {
                    EvidenceRegime::try_new(
                        RegimeId::from_raw(raw),
                        if raw == 0 { RegimeKind::Observational } else { RegimeKind::Experimental },
                        EvidenceKind::Available,
                        if raw == 0 { vec![] } else { vec![VariableId::from_raw(2)] },
                        if raw == 0 {
                            vec![]
                        } else {
                            vec![InterventionAssignment {
                                variable: VariableId::from_raw(2),
                                value: Value::Bool(raw == 2),
                            }]
                        },
                        measured.clone(),
                        if raw == 0 { "target" } else { "source" },
                        DistributionAvailability::Joint,
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            let bindings = (0..3)
                .map(|raw| RegimeBinding {
                    dataset_identity: None,
                    regime: RegimeId::from_raw(raw),
                    snapshot_identity: Arc::from(format!("restricted-{raw}")),
                    schema_names: Arc::from([]),
                    sampling: SamplingDesign::Independent,
                    weights: None,
                    dependence: DependenceGroup::IndependentStudies,
                })
                .collect::<Vec<_>>();
            let catalog = EvidenceCatalog::try_new(environments, regimes, bindings, None).unwrap();
            let snapshot = snapshot(&diagram, &query, &catalog);
            assert_eq!(snapshot.status(), &ZTransportFailureStatus::ProofObstruction);
            let wire = snapshot.to_wire().unwrap();
            assert_eq!(wire.version, 2);
            assert!(wire.obstruction.is_none());
            assert!(wire.z_obstruction.is_some());
            ZTransportFailureSnapshot::from_wire(&wire, SidLimits::default(), &ctx()).unwrap();

            let mut tampered = wire.clone();
            tampered.z_obstruction.as_mut().unwrap().terminal.treatments.clear();
            let error =
                ZTransportFailureSnapshot::from_wire(&tampered, SidLimits::default(), &ctx())
                    .unwrap_err();
            assert!(
                matches!(
                    error,
                    ZTransportPlanningError::Identification(
                        IdentificationError::InvalidDerivation { .. }
                    )
                ),
                "{error}"
            );
            let mut future = wire.clone();
            future.version = 3;
            assert!(matches!(
                ZTransportFailureSnapshot::from_wire(&future, SidLimits::default(), &ctx())
                    .unwrap_err(),
                ZTransportPlanningError::UnsupportedVersion { version: 3 }
            ));
            let mut digest = wire;
            digest.snapshot_digest = "00".repeat(32);
            assert!(matches!(
                ZTransportFailureSnapshot::from_wire(&digest, SidLimits::default(), &ctx())
                    .unwrap_err(),
                ZTransportPlanningError::DigestMismatch
            ));
        }
    }

    #[test]
    fn exhausted_snapshot_carries_a_limits_receipt_that_survives_replay() {
        let mut graph = Admg::with_variables(3);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
        let query = ZTransportQuery {
            outcomes: Arc::from([VariableId::from_raw(1)]),
            treatments: Arc::from([VariableId::from_raw(0)]),
            controllable: Arc::from([VariableId::from_raw(2)]),
            experiment_assignment: Arc::from([]),
            source: Arc::from("source"),
            target: Arc::from("target"),
        };
        let variables = (0..3)
            .map(|raw| VariableCoordinate {
                variable: VariableId::from_raw(raw),
                domain: VariableDomain::Binary,
                unit: None,
            })
            .collect::<Vec<_>>();
        let catalog = EvidenceCatalog::try_new(
            [
                Environment::try_new("source", variables.clone(), []).unwrap(),
                Environment::try_new("target", variables, []).unwrap(),
            ],
            [],
            [],
            None,
        )
        .unwrap();
        // A one-step budget stops the bounded search before it decides.
        let limits = SidLimits { steps: 1, depth: 256 };
        let snapshot =
            snapshot_z_transport_failure(&diagram, &query, &catalog, limits, &ctx()).unwrap();
        assert_eq!(snapshot.status(), &ZTransportFailureStatus::ExhaustedComputation);
        let receipt = snapshot.limits_receipt().expect("an exhausted snapshot carries a receipt");
        assert_eq!(receipt.budget, antecedent_identify::ZTransportBudgetKind::Steps);
        assert_eq!(receipt.steps_limit, 1);
        assert_eq!(receipt.depth_limit, 256);
        assert!(receipt.steps_consumed.is_some_and(|steps| steps >= 1));
        // The receipt roundtrips through the wire and re-verifies under the same
        // limits: a recompute must reproduce the identical receipt.
        let wire = snapshot.to_wire().unwrap();
        assert!(wire.limits_receipt.is_some());
        let restored = ZTransportFailureSnapshot::from_wire(&wire, limits, &ctx()).unwrap();
        assert_eq!(restored.limits_receipt(), snapshot.limits_receipt());
    }

    #[test]
    fn restricted_family_obstruction_survives_snapshot_replay_and_rejects_tampering() {
        let mut graph = Admg::with_variables(3);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
        let query = ZTransportQuery {
            outcomes: Arc::from([VariableId::from_raw(1)]),
            treatments: Arc::from([VariableId::from_raw(0)]),
            controllable: Arc::from([VariableId::from_raw(2)]),
            experiment_assignment: Arc::from([]),
            source: Arc::from("source"),
            target: Arc::from("target"),
        };
        let variables = (0..3)
            .map(|raw| VariableCoordinate {
                variable: VariableId::from_raw(raw),
                domain: VariableDomain::Binary,
                unit: None,
            })
            .collect::<Vec<_>>();
        let environments = [
            Environment::try_new("source", variables.clone(), []).unwrap(),
            Environment::try_new("target", variables, []).unwrap(),
        ];
        let measured: Vec<_> = (0..3).map(VariableId::from_raw).collect();
        let regimes = (0..3)
            .map(|raw| {
                EvidenceRegime::try_new(
                    RegimeId::from_raw(raw),
                    if raw == 0 { RegimeKind::Observational } else { RegimeKind::Experimental },
                    EvidenceKind::Available,
                    if raw == 0 { vec![] } else { vec![VariableId::from_raw(2)] },
                    if raw == 0 {
                        vec![]
                    } else {
                        vec![InterventionAssignment {
                            variable: VariableId::from_raw(2),
                            value: Value::Bool(raw == 2),
                        }]
                    },
                    measured.clone(),
                    if raw == 0 { "target" } else { "source" },
                    DistributionAvailability::Joint,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let bindings = (0..3)
            .map(|raw| RegimeBinding {
                dataset_identity: None,
                regime: RegimeId::from_raw(raw),
                snapshot_identity: Arc::from(format!("restricted-{raw}")),
                schema_names: Arc::from([]),
                sampling: SamplingDesign::Independent,
                weights: None,
                dependence: DependenceGroup::IndependentStudies,
            })
            .collect::<Vec<_>>();
        let catalog = EvidenceCatalog::try_new(environments, regimes, bindings, None).unwrap();
        let snapshot = snapshot(&diagram, &query, &catalog);
        assert_eq!(snapshot.status(), &ZTransportFailureStatus::ProofObstruction);
        let wire = snapshot.to_wire().unwrap();
        assert_eq!(wire.version, 2);
        assert!(wire.obstruction.is_none());
        assert!(wire.z_obstruction.is_some());
        ZTransportFailureSnapshot::from_wire(&wire, SidLimits::default(), &ctx()).unwrap();

        let mut tampered = wire.clone();
        tampered.z_obstruction.as_mut().unwrap().terminal.treatments.clear();
        let error = ZTransportFailureSnapshot::from_wire(&tampered, SidLimits::default(), &ctx())
            .unwrap_err();
        assert!(
            matches!(
                error,
                ZTransportPlanningError::Identification(
                    IdentificationError::InvalidDerivation { .. }
                )
            ),
            "{error}"
        );
        let mut future = wire.clone();
        future.version = 3;
        assert!(matches!(
            ZTransportFailureSnapshot::from_wire(&future, SidLimits::default(), &ctx())
                .unwrap_err(),
            ZTransportPlanningError::UnsupportedVersion { version: 3 }
        ));
        let mut digest = wire;
        digest.snapshot_digest = "00".repeat(32);
        assert!(matches!(
            ZTransportFailureSnapshot::from_wire(&digest, SidLimits::default(), &ctx())
                .unwrap_err(),
            ZTransportPlanningError::DigestMismatch
        ));
    }

    fn fixture() -> (SelectionDiagram, ZTransportQuery) {
        let mut graph = Admg::with_variables(4);
        for (a, b) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
            graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
        }
        for (a, b) in [(0, 3), (1, 3), (1, 2)] {
            graph.insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
        }
        let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
        let query = ZTransportQuery {
            outcomes: Arc::from([VariableId::from_raw(3)]),
            treatments: Arc::from([VariableId::from_raw(2)]),
            controllable: Arc::from([VariableId::from_raw(1)]),
            experiment_assignment: Arc::from([InterventionAssignment {
                variable: VariableId::from_raw(1),
                value: Value::Bool(false),
            }]),
            source: Arc::from("source"),
            target: Arc::from("target"),
        };
        (diagram, query)
    }

    fn catalog_with_high_regime() -> EvidenceCatalog {
        let source = Environment::try_new(
            "source",
            (0..4)
                .map(|raw| VariableCoordinate {
                    variable: VariableId::from_raw(raw),
                    domain: VariableDomain::Binary,
                    unit: None,
                })
                .collect::<Vec<_>>(),
            Arc::<[VariableId]>::from([]),
        )
        .unwrap();
        let regime = EvidenceRegime::try_new(
            RegimeId::from_raw(9),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [VariableId::from_raw(1)],
            [InterventionAssignment {
                variable: VariableId::from_raw(1),
                value: Value::Bool(true),
            }],
            (0..4).map(VariableId::from_raw).collect::<Vec<_>>(),
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let binding = RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(9),
            snapshot_identity: Arc::from("source-high"),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        };
        EvidenceCatalog::try_new([source], [regime], [binding], None).unwrap()
    }

    /// Z→X→Y with an observed confounder W→X, W→Y: the recursive `TRz` formula
    /// cites the target's observational joint. A catalog that holds the source
    /// experiment but not that joint is repaired by measuring the target
    /// population; the same measurement in the source is not sufficient.
    #[test]
    fn measuring_the_missing_target_joint_is_a_sufficient_candidate() {
        let mut graph = Admg::with_variables(5);
        for (a, b) in [(1, 2), (2, 3), (0, 2), (0, 3)] {
            graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
        }
        let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
        let (_, query) = fixture();
        let coordinates = (0..5)
            .map(|raw| VariableCoordinate {
                variable: VariableId::from_raw(raw),
                domain: VariableDomain::Binary,
                unit: None,
            })
            .collect::<Vec<_>>();
        let environment = |name: &str| {
            Environment::try_new(name, coordinates.clone(), Arc::<[VariableId]>::from([])).unwrap()
        };
        let experiment = EvidenceRegime::try_new(
            RegimeId::from_raw(1),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [VariableId::from_raw(1)],
            [InterventionAssignment {
                variable: VariableId::from_raw(1),
                value: Value::Bool(false),
            }],
            [VariableId::from_raw(0), VariableId::from_raw(2), VariableId::from_raw(3)],
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let base = EvidenceCatalog::try_new(
            [environment("source"), environment("target")],
            [experiment],
            [RegimeBinding {
                dataset_identity: None,
                regime: RegimeId::from_raw(1),
                snapshot_identity: Arc::from("source-do-z0"),
                schema_names: Arc::from([]),
                sampling: SamplingDesign::Independent,
                weights: None,
                dependence: DependenceGroup::IndependentStudies,
            }],
            None,
        )
        .unwrap();
        let snapshot = Arc::new(snapshot(&diagram, &query, &base));
        assert_eq!(snapshot.status(), &ZTransportFailureStatus::MissingEvidence);
        let measure = |id: &str, population: &str| {
            let regime = EvidenceRegime::try_new(
                RegimeId::from_raw(2),
                RegimeKind::Observational,
                EvidenceKind::Proposed,
                [],
                [],
                (0..5).map(VariableId::from_raw).collect::<Vec<_>>(),
                population,
                DistributionAvailability::Joint,
            )
            .unwrap();
            TransportEvidenceCandidate {
                id: Arc::from(id),
                delta: EvidenceCatalogDelta::try_new(&base, [regime]).unwrap(),
                design: CandidateDesign::Measure(crate::MeasurementPlan {
                    variables: (0..5).map(VariableId::from_raw).collect::<Vec<_>>().into(),
                    cost: crate::DesignCost { amount: 2.0, sample_budget: 50 },
                    tag: 1,
                }),
                recruitment_sampling: Arc::from(format!("{population} population")),
                feasibility_constraints: Arc::from([]),
                cost: crate::DesignCost { amount: 2.0, sample_budget: 50 },
            }
        };
        let plan = plan_z_transport_evidence(
            &snapshot,
            &ZTransportPlanSpec {
                candidates: vec![
                    measure("measure-source", "source"),
                    measure("measure-target", "target"),
                ],
                max_evaluated: 2,
                identification_limits: SidLimits::default(),
            },
            &ctx(),
        )
        .unwrap();
        assert_eq!(
            plan.ranked_sufficient,
            [Arc::<str>::from("measure-target")],
            "assessments: {:?}",
            plan.assessments
        );
    }

    #[test]
    fn failure_snapshot_wire_freezes_query_graph_catalog_and_obligation() {
        let (diagram, query) = fixture();
        let source = Environment::try_new(
            "source",
            (0..4)
                .map(|raw| VariableCoordinate {
                    variable: VariableId::from_raw(raw),
                    domain: VariableDomain::Binary,
                    unit: None,
                })
                .collect::<Vec<_>>(),
            Arc::<[VariableId]>::from([]),
        )
        .unwrap();
        let catalog = EvidenceCatalog::try_new([source], [], [], None).unwrap();
        let snapshot = snapshot(&diagram, &query, &catalog);
        assert_eq!(snapshot.status(), &ZTransportFailureStatus::MissingEvidence);
        assert!(snapshot.derivation().is_some());
        let wire = snapshot.to_wire().unwrap();
        assert_eq!(wire.version, 1);
        assert_eq!(wire.query.source, "source");
        assert_eq!(wire.query.experiment_assignment.len(), 1);
        assert_eq!(wire.graph.node_count, 4);
        assert!(!wire.catalog_digest.is_empty());
        assert_eq!(wire.obligations.len(), 2);
        assert_eq!(wire.proof_graph.as_ref().unwrap().factors.len(), 2);
        let restored =
            ZTransportFailureSnapshot::from_wire(&wire, SidLimits::default(), &ctx()).unwrap();
        assert!(restored.derivation().is_some());
        let mut changed_query = wire.clone();
        changed_query.query.source = "other-source".into();
        assert!(matches!(
            ZTransportFailureSnapshot::from_wire(&changed_query, SidLimits::default(), &ctx())
                .unwrap_err(),
            ZTransportPlanningError::Invalid(_) | ZTransportPlanningError::Identification(_)
        ));
        let mut changed_snapshot = wire.clone();
        changed_snapshot.obligations[0].push_str(" changed");
        assert!(matches!(
            ZTransportFailureSnapshot::from_wire(&changed_snapshot, SidLimits::default(), &ctx())
                .unwrap_err(),
            ZTransportPlanningError::Invalid(_)
        ));
        // Digests are insensitive to edge insertion order.
        let edges = wire.graph.directed.clone();
        let obligations = wire.obligations.clone();
        let mut reordered = wire.clone();
        reordered.graph.directed.reverse();
        assert_eq!(failure_snapshot_digest(&reordered).unwrap(), reordered.snapshot_digest);
        if (2..=5).contains(&edges.len()) {
            crate::identity_laws::set_laws(&edges, |items| {
                if items.iter().enumerate().any(|(i, edge)| items[..i].contains(edge)) {
                    return None;
                }
                let mut varied = wire.clone();
                varied.graph.directed = items.to_vec();
                failure_snapshot_digest(&varied).ok()
            });
        }
        if obligations.len() >= 2 {
            crate::identity_laws::ordered_laws(&obligations, |items| {
                let mut varied = wire.clone();
                varied.obligations = items.to_vec();
                failure_snapshot_digest(&varied).ok()
            });
        }
    }

    #[test]
    fn unsupported_and_exhausted_identification_are_typed_snapshot_statuses() {
        let (diagram, query) = fixture();
        let catalog = catalog_with_high_regime();
        let exhausted = snapshot_z_transport_failure(
            &diagram,
            &query,
            &catalog,
            SidLimits { steps: 0, depth: 1 },
            &ctx(),
        )
        .unwrap();
        assert_eq!(exhausted.status(), &ZTransportFailureStatus::ExhaustedComputation);
        assert_eq!(exhausted.obligations()[0].as_ref(), "z_transport.exhausted_computation");
        // The query has no controllable variable to experiment on: the family of experiments
        // the formula needs is empty, which no catalog can supply.
        let mut uncontrollable = query;
        uncontrollable.controllable = Arc::<[VariableId]>::from([]);
        let unsupported = snapshot_z_transport_failure(
            &diagram,
            &uncontrollable,
            &catalog,
            SidLimits::default(),
            &ctx(),
        )
        .unwrap();
        assert_eq!(unsupported.status(), &ZTransportFailureStatus::UnsupportedInput);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one proposal exercised through replay and every arrival outcome"
    )]
    fn proposal_replay_and_arrival_reidentify_against_actual_provider() {
        let (diagram, query) = fixture();
        let base = catalog_with_high_regime();
        let snapshot = Arc::new(snapshot(&diagram, &query, &base));
        let proposed = EvidenceRegime::try_new(
            RegimeId::from_raw(10),
            RegimeKind::Experimental,
            EvidenceKind::Proposed,
            [VariableId::from_raw(1)],
            [InterventionAssignment {
                variable: VariableId::from_raw(1),
                value: Value::Bool(false),
            }],
            (0..4).map(VariableId::from_raw).collect::<Vec<_>>(),
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let candidate = TransportEvidenceCandidate {
            id: Arc::from("low-z"),
            delta: EvidenceCatalogDelta::try_new(&base, [proposed.clone()]).unwrap(),
            design: CandidateDesign::Intervene(crate::ExperimentPlan {
                targets: Arc::from([VariableId::from_raw(1)]),
                cost: crate::DesignCost { amount: 1.0, sample_budget: 20 },
                tag: 7,
            }),
            recruitment_sampling: Arc::from("source population, joint measurement"),
            feasibility_constraints: Arc::from([]),
            cost: crate::DesignCost { amount: 1.0, sample_budget: 20 },
        };
        let measurement_regime = EvidenceRegime::try_new(
            RegimeId::from_raw(11),
            RegimeKind::Observational,
            EvidenceKind::Proposed,
            [],
            [],
            [VariableId::from_raw(1), VariableId::from_raw(3)],
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let mismatched_measurement = TransportEvidenceCandidate {
            id: Arc::from("incomplete-measurement-action"),
            delta: EvidenceCatalogDelta::try_new(&base, [measurement_regime]).unwrap(),
            design: CandidateDesign::Measure(crate::MeasurementPlan {
                variables: Arc::from([VariableId::from_raw(1)]),
                cost: crate::DesignCost { amount: 1.0, sample_budget: 20 },
                tag: 8,
            }),
            recruitment_sampling: Arc::from("source population"),
            feasibility_constraints: Arc::from([]),
            cost: crate::DesignCost { amount: 1.0, sample_budget: 20 },
        };
        assert!(matches!(
            validate_z_transport_candidate(&snapshot, &mismatched_measurement).unwrap_err(),
            ZTransportPlanningError::Invalid(_)
        ));

        // A syntactically valid design can still fail to supply the exact
        // factor: repeating the already available high-z regime is not a
        // substitute for the missing low-z regime.
        let redundant_high = EvidenceRegime::try_new(
            RegimeId::from_raw(12),
            RegimeKind::Experimental,
            EvidenceKind::Proposed,
            [VariableId::from_raw(1)],
            [InterventionAssignment {
                variable: VariableId::from_raw(1),
                value: Value::Bool(true),
            }],
            (0..4).map(VariableId::from_raw).collect::<Vec<_>>(),
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let insufficient_but_valid = TransportEvidenceCandidate {
            id: Arc::from("repeated-high-z"),
            delta: EvidenceCatalogDelta::try_new(&base, [redundant_high]).unwrap(),
            ..candidate.clone()
        };
        let tied_sufficient =
            TransportEvidenceCandidate { id: Arc::from("also-low-z"), ..candidate.clone() };
        let spec = ZTransportPlanSpec {
            candidates: vec![
                candidate.clone(),
                tied_sufficient,
                insufficient_but_valid,
                mismatched_measurement.clone(),
            ],
            max_evaluated: 1,
            identification_limits: SidLimits::default(),
        };
        let plan = plan_z_transport_evidence(&snapshot, &spec, &ctx()).unwrap();
        assert_eq!(
            plan.ranked_sufficient,
            [Arc::<str>::from("low-z")],
            "assessments: {:?}",
            plan.assessments
        );
        assert!(plan.truncated());
        assert_eq!(plan.evaluated, [Arc::<str>::from("low-z")]);
        assert_eq!(
            plan.unevaluated,
            [
                Arc::<str>::from("also-low-z"),
                Arc::from("repeated-high-z"),
                Arc::from("incomplete-measurement-action"),
            ]
        );
        assert_eq!(plan.candidate_universe_size, 4);
        assert!(matches!(
            plan_z_transport_evidence(
                &snapshot,
                &ZTransportPlanSpec { max_evaluated: 0, ..spec.clone() },
                &ctx()
            )
            .unwrap_err(),
            ZTransportPlanningError::InvalidSpec(_)
        ));
        let full = plan_z_transport_evidence(
            &snapshot,
            &ZTransportPlanSpec { max_evaluated: 4, ..spec },
            &ctx(),
        )
        .unwrap();
        assert!(!full.truncated());
        assert_eq!(full.ranked_sufficient, [Arc::<str>::from("also-low-z"), Arc::from("low-z")]);
        assert!(matches!(full.assessments[2].outcome, ZTransportCandidateOutcome::Rejected { .. }));
        let ZTransportCandidateOutcome::Rejected { reason } = &full.assessments[2].outcome else {
            panic!("a repeated high-z experiment cannot repair the missing low-z factor");
        };
        assert!(reason.contains("missing"), "unexpected rejection: {reason}");
        let ZTransportCandidateOutcome::VerifiedSufficient(proposal) = &plan.assessments[0].outcome
        else {
            panic!("proposed joint evidence should complete the family");
        };
        proposal.replay().unwrap();
        let proposal_wire = proposal.to_wire().unwrap();
        let encoded = serde_json::to_vec(&proposal_wire).unwrap();
        let decoded: ZTransportProposalWire = serde_json::from_slice(&encoded).unwrap();
        let restored = decoded.replay(SidLimits::default(), &ctx()).unwrap();
        restored.replay().unwrap();
        let mut stale_proposal = decoded.clone();
        stale_proposal.snapshot.query.source = "other-source".into();
        assert!(stale_proposal.replay(SidLimits::default(), &ctx()).is_err());
        let mut future = decoded;
        future.version = 2;
        assert!(matches!(
            future.replay(SidLimits::default(), &ctx()).unwrap_err(),
            ZTransportPlanningError::UnsupportedVersion { version: 2 }
        ));

        let mut actual_regime = proposed;
        actual_regime.evidence_kind = EvidenceKind::Available;
        let actual_binding = RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(10),
            snapshot_identity: Arc::from("source-low-arrival"),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        };
        let actual = EvidenceCatalog::try_new(
            Arc::clone(&base.environments),
            [base.regimes[0].clone(), actual_regime],
            [base.bindings[0].clone(), actual_binding],
            None,
        )
        .unwrap();
        let arrived = proposal.receive(&actual, "source-low-arrival").unwrap();
        assert_eq!(arrived.provider_snapshot.as_ref(), "source-low-arrival");
        assert_eq!(arrived.functional.catalog().regimes.len(), 2);
        assert!(restored.receive(&actual, "source-low-arrival").is_ok());
        assert!(matches!(
            proposal.receive(&actual, "source-high").unwrap_err(),
            ZTransportPlanningError::Invalid(_)
        ));

        let changed_value = EvidenceRegime::try_new(
            RegimeId::from_raw(10),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [VariableId::from_raw(1)],
            [InterventionAssignment {
                variable: VariableId::from_raw(1),
                value: Value::Bool(true),
            }],
            (0..4).map(VariableId::from_raw).collect::<Vec<_>>(),
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let mismatched = EvidenceCatalog::try_new(
            Arc::clone(&base.environments),
            [base.regimes[0].clone(), changed_value],
            [
                base.bindings[0].clone(),
                RegimeBinding {
                    dataset_identity: None,
                    regime: RegimeId::from_raw(10),
                    snapshot_identity: Arc::from("source-low-arrival"),
                    schema_names: Arc::from([]),
                    sampling: SamplingDesign::Independent,
                    weights: None,
                    dependence: DependenceGroup::IndependentStudies,
                },
            ],
            None,
        )
        .unwrap();
        assert!(matches!(
            proposal.receive(&mismatched, "source-low-arrival").unwrap_err(),
            ZTransportPlanningError::Invalid(_)
        ));

        let changed_source = EvidenceRegime::try_new(
            RegimeId::from_raw(10),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [VariableId::from_raw(1)],
            [InterventionAssignment {
                variable: VariableId::from_raw(1),
                value: Value::Bool(false),
            }],
            (0..4).map(VariableId::from_raw).collect::<Vec<_>>(),
            "other-source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let other_source = Environment::try_new(
            "other-source",
            (0..4)
                .map(|raw| VariableCoordinate {
                    variable: VariableId::from_raw(raw),
                    domain: VariableDomain::Binary,
                    unit: None,
                })
                .collect::<Vec<_>>(),
            Arc::<[VariableId]>::from([]),
        )
        .unwrap();
        let wrong_source = EvidenceCatalog::try_new(
            [base.environments[0].clone(), other_source],
            [base.regimes[0].clone(), changed_source],
            [base.bindings[0].clone(), actual.bindings[1].clone()],
            None,
        )
        .unwrap();
        assert!(matches!(
            proposal.receive(&wrong_source, "source-low-arrival").unwrap_err(),
            ZTransportPlanningError::Invalid(_)
        ));

        let insufficient_law = EvidenceRegime::try_new(
            RegimeId::from_raw(10),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [VariableId::from_raw(1)],
            [InterventionAssignment {
                variable: VariableId::from_raw(1),
                value: Value::Bool(false),
            }],
            [VariableId::from_raw(1)],
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let insufficient = EvidenceCatalog::try_new(
            Arc::clone(&base.environments),
            [base.regimes[0].clone(), insufficient_law],
            [base.bindings[0].clone(), actual.bindings[1].clone()],
            None,
        )
        .unwrap();
        // An arriving regime that measures less than the proposed one is not
        // the proposal's evidence; it is refused before the formula is bound,
        // so a proposal that was checked against the hypothetical catalog can
        // never reach binding with insufficient evidence.
        assert!(matches!(
            proposal.receive(&insufficient, "source-low-arrival").unwrap_err(),
            ZTransportPlanningError::Invalid(message) if message.contains("differs from proposal")
        ));
    }

    /// The proposal fixtures: a catalog missing the low-z regime, its failure snapshot, one
    /// sufficient candidate, and a spec ranking it against tied, insufficient and
    /// mismatched alternatives.
    struct ProposalFixture {
        base: EvidenceCatalog,
        snapshot: Arc<ZTransportFailureSnapshot>,
        proposed: EvidenceRegime,
        mismatched_measurement: TransportEvidenceCandidate,
        spec: ZTransportPlanSpec,
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one fixture building every candidate the proposal tests exercise"
    )]
    fn proposal_fixture() -> ProposalFixture {
        let (diagram, query) = fixture();
        let base = catalog_with_high_regime();
        let snapshot = Arc::new(snapshot(&diagram, &query, &base));
        let proposed = EvidenceRegime::try_new(
            RegimeId::from_raw(10),
            RegimeKind::Experimental,
            EvidenceKind::Proposed,
            [VariableId::from_raw(1)],
            [InterventionAssignment {
                variable: VariableId::from_raw(1),
                value: Value::Bool(false),
            }],
            (0..4).map(VariableId::from_raw).collect::<Vec<_>>(),
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let candidate = TransportEvidenceCandidate {
            id: Arc::from("low-z"),
            delta: EvidenceCatalogDelta::try_new(&base, [proposed.clone()]).unwrap(),
            design: CandidateDesign::Intervene(crate::ExperimentPlan {
                targets: Arc::from([VariableId::from_raw(1)]),
                cost: crate::DesignCost { amount: 1.0, sample_budget: 20 },
                tag: 7,
            }),
            recruitment_sampling: Arc::from("source population, joint measurement"),
            feasibility_constraints: Arc::from([]),
            cost: crate::DesignCost { amount: 1.0, sample_budget: 20 },
        };
        let measurement_regime = EvidenceRegime::try_new(
            RegimeId::from_raw(11),
            RegimeKind::Observational,
            EvidenceKind::Proposed,
            [],
            [],
            [VariableId::from_raw(1), VariableId::from_raw(3)],
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let mismatched_measurement = TransportEvidenceCandidate {
            id: Arc::from("incomplete-measurement-action"),
            delta: EvidenceCatalogDelta::try_new(&base, [measurement_regime]).unwrap(),
            design: CandidateDesign::Measure(crate::MeasurementPlan {
                variables: Arc::from([VariableId::from_raw(1)]),
                cost: crate::DesignCost { amount: 1.0, sample_budget: 20 },
                tag: 8,
            }),
            recruitment_sampling: Arc::from("source population"),
            feasibility_constraints: Arc::from([]),
            cost: crate::DesignCost { amount: 1.0, sample_budget: 20 },
        };
        // A syntactically valid design can still fail to supply the exact
        // factor: repeating the already available high-z regime is not a
        // substitute for the missing low-z regime.
        let redundant_high = EvidenceRegime::try_new(
            RegimeId::from_raw(12),
            RegimeKind::Experimental,
            EvidenceKind::Proposed,
            [VariableId::from_raw(1)],
            [InterventionAssignment {
                variable: VariableId::from_raw(1),
                value: Value::Bool(true),
            }],
            (0..4).map(VariableId::from_raw).collect::<Vec<_>>(),
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let insufficient_but_valid = TransportEvidenceCandidate {
            id: Arc::from("repeated-high-z"),
            delta: EvidenceCatalogDelta::try_new(&base, [redundant_high]).unwrap(),
            ..candidate.clone()
        };
        let tied_sufficient =
            TransportEvidenceCandidate { id: Arc::from("also-low-z"), ..candidate.clone() };
        let spec = ZTransportPlanSpec {
            candidates: vec![
                candidate.clone(),
                tied_sufficient,
                insufficient_but_valid,
                mismatched_measurement.clone(),
            ],
            max_evaluated: 1,
            identification_limits: SidLimits::default(),
        };
        ProposalFixture { base, snapshot, proposed, mismatched_measurement, spec }
    }

    #[test]
    fn a_measurement_candidate_that_does_not_complete_its_regime_is_invalid() {
        let ProposalFixture { snapshot, mismatched_measurement, .. } = proposal_fixture();
        assert!(matches!(
            validate_z_transport_candidate(&snapshot, &mismatched_measurement).unwrap_err(),
            ZTransportPlanningError::Invalid(_)
        ));
    }

    #[test]
    fn planning_ranks_only_verified_candidates_and_reports_truncation() {
        let ProposalFixture { snapshot, spec, .. } = proposal_fixture();
        let plan = plan_z_transport_evidence(&snapshot, &spec, &ctx()).unwrap();
        assert_eq!(
            plan.ranked_sufficient,
            [Arc::<str>::from("low-z")],
            "assessments: {:?}",
            plan.assessments
        );
        assert!(plan.truncated());
        assert_eq!(plan.evaluated, [Arc::<str>::from("low-z")]);
        assert_eq!(
            plan.unevaluated,
            [
                Arc::<str>::from("also-low-z"),
                Arc::from("repeated-high-z"),
                Arc::from("incomplete-measurement-action"),
            ]
        );
        assert_eq!(plan.candidate_universe_size, 4);
        assert!(matches!(
            plan_z_transport_evidence(
                &snapshot,
                &ZTransportPlanSpec { max_evaluated: 0, ..spec.clone() },
                &ctx()
            )
            .unwrap_err(),
            ZTransportPlanningError::InvalidSpec(_)
        ));
        let full = plan_z_transport_evidence(
            &snapshot,
            &ZTransportPlanSpec { max_evaluated: 4, ..spec },
            &ctx(),
        )
        .unwrap();
        assert!(!full.truncated());
        assert_eq!(full.ranked_sufficient, [Arc::<str>::from("also-low-z"), Arc::from("low-z")]);
        assert!(matches!(full.assessments[2].outcome, ZTransportCandidateOutcome::Rejected { .. }));
        let ZTransportCandidateOutcome::Rejected { reason } = &full.assessments[2].outcome else {
            panic!("a repeated high-z experiment cannot repair the missing low-z factor");
        };
        assert!(reason.contains("missing"), "unexpected rejection: {reason}");
    }

    #[test]
    fn a_verified_proposal_replays_through_its_wire_and_refuses_stale_or_future_wires() {
        let ProposalFixture { snapshot, spec, .. } = proposal_fixture();
        let plan = plan_z_transport_evidence(&snapshot, &spec, &ctx()).unwrap();
        let ZTransportCandidateOutcome::VerifiedSufficient(proposal) = &plan.assessments[0].outcome
        else {
            panic!("proposed joint evidence should complete the family");
        };
        proposal.replay().unwrap();
        let proposal_wire = proposal.to_wire().unwrap();
        let encoded = serde_json::to_vec(&proposal_wire).unwrap();
        let decoded: ZTransportProposalWire = serde_json::from_slice(&encoded).unwrap();
        let restored = decoded.replay(SidLimits::default(), &ctx()).unwrap();
        restored.replay().unwrap();
        let mut stale_proposal = decoded.clone();
        stale_proposal.snapshot.query.source = "other-source".into();
        assert!(stale_proposal.replay(SidLimits::default(), &ctx()).is_err());
        let mut future = decoded;
        future.version = 2;
        assert!(matches!(
            future.replay(SidLimits::default(), &ctx()).unwrap_err(),
            ZTransportPlanningError::UnsupportedVersion { version: 2 }
        ));
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one proposal exercised through every arrival outcome"
    )]
    fn proposal_arrival_reidentifies_against_the_actual_provider() {
        let ProposalFixture { base, snapshot, proposed, spec, .. } = proposal_fixture();
        let plan = plan_z_transport_evidence(&snapshot, &spec, &ctx()).unwrap();
        let ZTransportCandidateOutcome::VerifiedSufficient(proposal) = &plan.assessments[0].outcome
        else {
            panic!("proposed joint evidence should complete the family");
        };
        let decoded: ZTransportProposalWire =
            serde_json::from_slice(&serde_json::to_vec(&proposal.to_wire().unwrap()).unwrap())
                .unwrap();
        let restored = decoded.replay(SidLimits::default(), &ctx()).unwrap();
        let mut actual_regime = proposed;
        actual_regime.evidence_kind = EvidenceKind::Available;
        let actual_binding = RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(10),
            snapshot_identity: Arc::from("source-low-arrival"),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        };
        let actual = EvidenceCatalog::try_new(
            Arc::clone(&base.environments),
            [base.regimes[0].clone(), actual_regime],
            [base.bindings[0].clone(), actual_binding],
            None,
        )
        .unwrap();
        let arrived = proposal.receive(&actual, "source-low-arrival").unwrap();
        assert_eq!(arrived.provider_snapshot.as_ref(), "source-low-arrival");
        assert_eq!(arrived.functional.catalog().regimes.len(), 2);
        assert!(restored.receive(&actual, "source-low-arrival").is_ok());
        assert!(matches!(
            proposal.receive(&actual, "source-high").unwrap_err(),
            ZTransportPlanningError::Invalid(_)
        ));

        let changed_value = EvidenceRegime::try_new(
            RegimeId::from_raw(10),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [VariableId::from_raw(1)],
            [InterventionAssignment {
                variable: VariableId::from_raw(1),
                value: Value::Bool(true),
            }],
            (0..4).map(VariableId::from_raw).collect::<Vec<_>>(),
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let mismatched = EvidenceCatalog::try_new(
            Arc::clone(&base.environments),
            [base.regimes[0].clone(), changed_value],
            [
                base.bindings[0].clone(),
                RegimeBinding {
                    dataset_identity: None,
                    regime: RegimeId::from_raw(10),
                    snapshot_identity: Arc::from("source-low-arrival"),
                    schema_names: Arc::from([]),
                    sampling: SamplingDesign::Independent,
                    weights: None,
                    dependence: DependenceGroup::IndependentStudies,
                },
            ],
            None,
        )
        .unwrap();
        assert!(matches!(
            proposal.receive(&mismatched, "source-low-arrival").unwrap_err(),
            ZTransportPlanningError::Invalid(_)
        ));

        let changed_source = EvidenceRegime::try_new(
            RegimeId::from_raw(10),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [VariableId::from_raw(1)],
            [InterventionAssignment {
                variable: VariableId::from_raw(1),
                value: Value::Bool(false),
            }],
            (0..4).map(VariableId::from_raw).collect::<Vec<_>>(),
            "other-source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let other_source = Environment::try_new(
            "other-source",
            (0..4)
                .map(|raw| VariableCoordinate {
                    variable: VariableId::from_raw(raw),
                    domain: VariableDomain::Binary,
                    unit: None,
                })
                .collect::<Vec<_>>(),
            Arc::<[VariableId]>::from([]),
        )
        .unwrap();
        let wrong_source = EvidenceCatalog::try_new(
            [base.environments[0].clone(), other_source],
            [base.regimes[0].clone(), changed_source],
            [base.bindings[0].clone(), actual.bindings[1].clone()],
            None,
        )
        .unwrap();
        assert!(matches!(
            proposal.receive(&wrong_source, "source-low-arrival").unwrap_err(),
            ZTransportPlanningError::Invalid(_)
        ));

        let insufficient_law = EvidenceRegime::try_new(
            RegimeId::from_raw(10),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [VariableId::from_raw(1)],
            [InterventionAssignment {
                variable: VariableId::from_raw(1),
                value: Value::Bool(false),
            }],
            [VariableId::from_raw(1)],
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let insufficient = EvidenceCatalog::try_new(
            Arc::clone(&base.environments),
            [base.regimes[0].clone(), insufficient_law],
            [base.bindings[0].clone(), actual.bindings[1].clone()],
            None,
        )
        .unwrap();
        // An arriving regime that measures less than the proposed one is not
        // the proposal's evidence; it is refused before the formula is bound,
        // so a proposal that was checked against the hypothetical catalog can
        // never reach binding with insufficient evidence.
        assert!(matches!(
            proposal.receive(&insufficient, "source-low-arrival").unwrap_err(),
            ZTransportPlanningError::Invalid(message) if message.contains("differs from proposal")
        ));
    }

    /// `graph_digest`: edge lists and selection targets are sets (sorted; the graph and
    /// the diagram refuse repeats), so another insertion order keeps the digest and a
    /// changed edge or target changes it. A diagram whose node `i` is not variable `i`
    /// is refused: the stored wire would name the wrong variables.
    #[test]
    fn identity_site_graph_digest_is_order_free_and_label_bound() {
        let edges = [(0, 1), (1, 2), (2, 3), (0, 3)];
        let bidirected = [(0, 3), (1, 3), (1, 2)];
        let diagram = |directed: &[(u32, u32)], targets: &[u32]| {
            let mut graph = Admg::with_variables(4);
            for &(a, b) in directed {
                graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
            }
            for &(a, b) in &bidirected {
                graph
                    .insert_bidirected(DenseNodeId::from_raw(b), DenseNodeId::from_raw(a))
                    .unwrap();
            }
            let targets: Vec<VariableId> =
                targets.iter().map(|&t| VariableId::from_raw(t)).collect();
            SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from(targets)).unwrap()
        };
        let mut reversed = edges;
        reversed.reverse();
        let base = graph_digest(&diagram(&edges, &[1, 2])).unwrap();
        assert_eq!(base, graph_digest(&diagram(&reversed, &[2, 1])).unwrap());
        assert_ne!(base, graph_digest(&diagram(&edges[1..], &[1, 2])).unwrap());
        assert_ne!(base, graph_digest(&diagram(&edges, &[1])).unwrap());

        let mut relabelled = Admg::empty();
        for raw in [1, 0, 2, 3] {
            relabelled
                .add_node(antecedent_core::NodeRef::Static(VariableId::from_raw(raw)))
                .unwrap();
        }
        let relabelled =
            SelectionDiagram::try_new(relabelled, Arc::<[VariableId]>::from([])).unwrap();
        assert!(matches!(graph_digest(&relabelled), Err(ZTransportPlanningError::Invalid(_))));
    }
}
