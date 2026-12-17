//! The derived claim of a bridge: its own identity, assumptions, provenance
//! and receipt, with the source claim left separately inspectable.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::assumption::{AssumptionSet, AssumptionSource, AssumptionStatus};
use antecedent_core::identity::{CanonicalWriter, ContractIdentities, SemanticDigest};

use super::contract::{
    BridgeAssumption, BridgeContract, NonlinearMap, PointPropagation, TransportabilityPremise,
};
use super::kind::{BridgeKind, ValueKind};
use super::mapping::{MappingKind, TrialLevelFit};
use super::refusal::{
    BridgeRefusal, interval_not_supported, provenance_failed, quantity_mismatch, source_not_point,
    standing_exceeds_source, units_mismatch,
};
use crate::claim::{
    ClaimDomains, ClaimEnvelope, ClaimFreshness, ClaimKind, DomainStatus, HandoffReceipt,
    derived_exceeds_parents,
};
use crate::obligation::{ObligationCoordinate, ObligationKind, ObligationRecord, ObligationScope};
use crate::provenance::{ProvenanceGraph, ProvenanceNode};
use crate::quantity::{QuantityMismatch, ScientificQuantity};
use crate::reasoning::{
    AssumptionSlot, ReasoningView, SlotAvailability, UncertaintyComponent, UncertaintySlot,
    UncertaintySource,
};

/// Version word written into every bridged claim identity.
pub const BRIDGE_CLAIM_IDENTITY_VERSION: u64 = 1;

const TAG_CLAIM: &str = "antecedent.scientific_bridge.claim";
const TAG_TARGET: &str = "antecedent.scientific_bridge.target";

/// Section word that opens the identity suffix of a claim that carries a propagated
/// variance. Written only then, so every other bridged claim keeps its identity.
const PROPAGATION_SECTION: u64 = 0x9A07;

/// The claim being bridged and the quantity it is about.
///
/// A claim envelope does not carry its quantity, so the producer states it
/// here; the contract's source quantity must be the same coordinate, and the
/// claim's units must agree with it.
#[derive(Clone, Copy, Debug)]
pub struct BridgeSource<'a> {
    /// The source claim, left unchanged.
    pub claim: &'a ClaimEnvelope,
    /// The quantity the source claim is about.
    pub quantity: &'a ScientificQuantity,
}

/// A claim derived across a bridge.
///
/// The source claim is not part of it and is not modified: [`Self::source_claim_id`]
/// names it, and [`Self::claim`] is a different claim with a different
/// identity, a derivation provenance chain and the assumptions the bridge
/// states. It never reports identification, support or uncertainty the source
/// does not establish for the target quantity.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct BridgedClaim {
    /// The derived claim envelope.
    pub claim: ClaimEnvelope,
    /// The contract the claim was derived under.
    pub contract: BridgeContract,
    /// Identity of the contract.
    pub contract_identity: SemanticDigest,
    /// Identity of the source claim.
    pub source_claim_id: SemanticDigest,
    /// The source value.
    pub source_value: f64,
    /// The bridged value.
    pub value: f64,
    /// The kind of object the value is.
    pub value_kind: ValueKind,
    /// The mapping that carried the value.
    pub mapping: MappingKind,
    /// The trial-level fit, when the mapping fitted one.
    pub fit: Option<TrialLevelFit>,
    /// Whether the bridge carries evidence established elsewhere than the
    /// claim's population or regime, under a declared premise.
    pub transported: bool,
    /// The propagated uncertainty of the bridged value, when the source carried a
    /// standard error and the contract declares the mapping uncertainty and the
    /// dependence the propagation needs. The claim value stays the plug-in value; this
    /// is read as an uncalibrated spread.
    pub propagation: Option<PointPropagation>,
    /// Ancestry: the source claim and this derivation.
    pub provenance: ProvenanceGraph,
    /// Derivation receipt: what was retained, omitted and left unresolved.
    pub receipt: HandoffReceipt,
}

/// The identity of the claim a contract derives from a source claim.
///
/// It binds the contract identity (which binds both quantities, the mapping
/// and every declared assumption) and the source claim identity.
#[must_use]
pub fn bridged_claim_id(contract: SemanticDigest, source_claim: SemanticDigest) -> SemanticDigest {
    SemanticDigest::from_bytes(claim_identity_prefix(contract, source_claim).finish())
}

/// The identity of the claim a contract derives from a source claim whose bridged value
/// carries a propagated variance: [`bridged_claim_id`] extended by the propagation, so a
/// claim propagated from another standard error is another claim.
#[must_use]
pub fn bridged_claim_id_with_propagation(
    contract: SemanticDigest,
    source_claim: SemanticDigest,
    propagation: &PointPropagation,
) -> SemanticDigest {
    let mut out = claim_identity_prefix(contract, source_claim);
    out.word(PROPAGATION_SECTION);
    propagation.write(&mut out);
    SemanticDigest::from_bytes(out.finish())
}

fn claim_identity_prefix(
    contract: SemanticDigest,
    source_claim: SemanticDigest,
) -> CanonicalWriter {
    let mut out = CanonicalWriter::new(TAG_CLAIM);
    out.word(BRIDGE_CLAIM_IDENTITY_VERSION)
        .bytes(contract.as_bytes())
        .bytes(source_claim.as_bytes());
    out
}

pub(super) const fn mismatch_name(mismatch: QuantityMismatch) -> &'static str {
    match mismatch {
        QuantityMismatch::InvalidCoordinate => "invalid_coordinate",
        QuantityMismatch::Variable => "variable",
        QuantityMismatch::Units => "units",
        QuantityMismatch::Population => "population",
        QuantityMismatch::Regime => "regime",
        QuantityMismatch::Horizon => "horizon",
        QuantityMismatch::Functional => "functional",
        QuantityMismatch::Conditioning => "conditioning",
        QuantityMismatch::Transform => "transform",
    }
}

pub(super) fn is_alignment_evidence(item: &str) -> bool {
    item.starts_with("alignment:")
        || ["joint_draws", "covariance", "replicate_ids"]
            .iter()
            .any(|kind| item == *kind || item.starts_with(&format!("{kind}:")))
}

pub(super) fn node(id: SemanticDigest, operation: &str, parents: &[Arc<str>]) -> ProvenanceNode {
    ProvenanceNode {
        artifact_id: Arc::from(id.to_hex()),
        operation: Arc::from(operation),
        parents: parents.iter().cloned().collect(),
        assumptions: AssumptionSet::new(),
        library_version: Arc::from(antecedent_core::VERSION),
        config_digest: None,
    }
}

/// The scope of an obligation a bridge raises about its target quantity: bound
/// to the coordinate of that quantity (population, regime, variable, units and
/// horizon) and to `step`, the part of the bridge that left it open.
pub(super) fn bridge_scope(contract: &BridgeContract, step: &str) -> ObligationScope {
    ObligationScope::Bound { coordinate: ObligationCoordinate::of(&contract.target.quantity, step) }
}

/// A premise passed on from the source claim `origin`: re-bound to the target
/// quantity's coordinate, keeping the identity of the claim it came from and the
/// binding it had there, so the same premise of another source stays distinct.
pub(super) fn bind_passed_on(
    contract: &BridgeContract,
    origin: SemanticDigest,
    mut record: ObligationRecord,
) -> ObligationRecord {
    let step = format!(
        "pass_on:{}:{}",
        origin.to_hex(),
        crate::evidence_obligation::scope_identity_text(record.scope)
    );
    record.scope = bridge_scope(contract, &step);
    record
}

/// The unresolved obligations of the source claim, re-bound for the bridged claim.
pub(super) fn passed_on_source_obligations(
    contract: &BridgeContract,
    origin: SemanticDigest,
    source: &ClaimEnvelope,
) -> Vec<ObligationRecord> {
    source_obligations(source)
        .into_iter()
        .map(|record| bind_passed_on(contract, origin, record))
        .collect()
}

/// The obligation a declared bridge assumption records.
///
/// The record is a user assertion at status declared. Evidence named on the
/// assumption is copied onto the record and does not resolve it.
pub fn obligation(contract: &BridgeContract, assumption: &BridgeAssumption) -> ObligationRecord {
    let mut record = ObligationRecord::new(
        format!("bridge:{}", assumption.id),
        bridge_scope(contract, "bridge_assumption"),
        AssumptionSource::UserDeclared,
        ObligationKind::UserAssertion,
        AssumptionStatus::Declared,
        assumption.statement.as_str(),
    );
    record.evidence = assumption.evidence.as_deref().map(Arc::from);
    record
}

/// Admit the source point at its declared scientific coordinate before any
/// mapping or uncertainty propagation. Support remains the caller's first check.
fn source_point_value(
    contract: &BridgeContract,
    source: &BridgeSource<'_>,
) -> Result<f64, BridgeRefusal> {
    if let Err(mismatch) = source.quantity.require_same_coordinate(&contract.source.quantity) {
        return Err(quantity_mismatch(
            mismatch_name(mismatch),
            contract.source.quantity.canonical_identity(),
            source.quantity.canonical_identity(),
        ));
    }
    if let Some(units) = &source.claim.outcome_units
        && &**units != source.quantity.units.as_str()
    {
        return Err(units_mismatch(source.quantity.units.clone(), units.to_string()));
    }
    if source.claim.kind != ClaimKind::Point {
        return Err(source_not_point(source.claim.kind.as_str()));
    }
    source
        .claim
        .value
        .filter(|value| value.is_finite())
        .ok_or_else(|| source_not_point("no_finite_value"))
}

/// Derive the claim a contract supports from a source claim.
///
/// Nothing is derived unless the contract supports its bridge
/// ([`BridgeContract::check_support`]) and the source claim is a finite
/// point value about the contract's source quantity.
///
/// # Errors
/// The first failed check, as a coded refusal: a contract that does not
/// support its bridge; a source claim about another quantity or in other units;
/// a source that is not a finite point value; a value outside the mapping's
/// validated or attainable range.
pub fn derive_bridged_claim(
    contract: &BridgeContract,
    source: &BridgeSource<'_>,
) -> Result<BridgedClaim, BridgeRefusal> {
    derive_bridged_claim_propagating(contract, source, None, None)
}

/// Derive the claim a contract supports from a source claim whose estimate carries
/// `standard_error`, with the propagated uncertainty of the bridged value.
///
/// The claim value is the plug-in value of the mapping. When `standard_error` is given and
/// the contract declares mapping uncertainty or source dependence, the claim also carries
/// the first-order propagated variance and mean ([`PointPropagation`]), recorded as an
/// uncertainty component read as an uncalibrated spread; `nonlinear` additionally reports
/// the second-moment expectation of a nonlinear map of the propagated law. A claim with no
/// propagation is [`derive_bridged_claim`]'s, with its identity unchanged.
///
/// # Errors
/// Those of [`derive_bridged_claim`]; a standard error that is not finite and
/// non-negative; a declared uncertainty with no declared dependence (or the reverse); a
/// covariance no joint law has; a nonlinear map of a mean alone.
pub fn derive_bridged_claim_propagating(
    contract: &BridgeContract,
    source: &BridgeSource<'_>,
    standard_error: Option<f64>,
    nonlinear: Option<NonlinearMap>,
) -> Result<BridgedClaim, BridgeRefusal> {
    let support = contract.check_support()?;
    let source_value = source_point_value(contract, source)?;
    let applied = contract.mapping.apply(source_value, support.direction)?;
    let propagation = super::contract::propagate_point(
        contract,
        &contract.mapping,
        support.direction,
        source_value,
        applied.value,
        standard_error,
        nonlinear,
    )?;

    let contract_identity = contract.identity();
    let source_claim_id = source.claim.claim_id;
    let claim_id = match &propagation {
        None => bridged_claim_id(contract_identity, source_claim_id),
        Some(propagation) => {
            bridged_claim_id_with_propagation(contract_identity, source_claim_id, propagation)
        }
    };
    let identities = bridged_identities(contract, contract_identity, &source.claim.identities);
    let reasoning = bridged_reasoning(contract, propagation.as_ref(), source.claim);
    // Nothing about the target quantity was identified, supported or evaluated on data:
    // the source's evaluated status is the source's own and stays on the source claim.
    let domains = bridged_domains();
    let mut evidence: Vec<Arc<str>> =
        source.claim.evidence.iter().filter(|item| !is_alignment_evidence(item)).cloned().collect();
    evidence.push(Arc::from(format!("bridge:{}", contract_identity.to_hex())));
    evidence.push(Arc::from(format!("bridge_source:{}", source_claim_id.to_hex())));
    evidence.push(Arc::from(format!("bridge_kind:{}", contract.kind.as_str())));
    if let Some(uncertainty) = &contract.mapping_uncertainty {
        evidence.push(Arc::from(format!("mapping_uncertainty:{}", uncertainty.id)));
    }
    if let Some(dependence) = &contract.source_dependence {
        let label = match dependence {
            super::contract::SourceMappingDependence::SharedTrialMean { evidence: name } => {
                format!("source_dependence:shared_trial_mean:{name}")
            }
            super::contract::SourceMappingDependence::Independent { evidence: name } => {
                format!("source_dependence:independent:{name}")
            }
            super::contract::SourceMappingDependence::SlopeCovariance {
                evidence: name, ..
            } => {
                format!("source_dependence:covariance:{name}")
            }
        };
        evidence.push(Arc::from(label));
    }
    if let Some(bridge) = &contract.estimand_bridge {
        evidence.push(Arc::from(format!("estimand_bridge:{}", bridge.id)));
    }
    if propagation.is_some() {
        evidence.push(Arc::from(format!(
            "bridge_reading:{}",
            super::contract::POINT_PROPAGATION_LABEL
        )));
    }
    let envelope = ClaimEnvelope::new(
        claim_id,
        identities,
        ClaimKind::Point,
        Some(applied.value),
        Some(Arc::from(contract.target.quantity.units.as_str())),
        reasoning,
        domains,
        source.claim.execution,
        evidence,
    );
    // The bridged claim answers to the one derivation rule: no standing its source lacks.
    if derived_exceeds_parents(&[source.claim], &envelope).is_some() {
        return Err(standing_exceeds_source());
    }

    let mut provenance = ProvenanceGraph::new();
    let source_hex: Arc<str> = Arc::from(source_claim_id.to_hex());
    let operation = format!("scientific_bridge:{}", contract.kind.as_str());
    let record_failed = |_| provenance_failed();
    provenance.try_push(node(source_claim_id, "source_claim", &[])).map_err(record_failed)?;
    provenance
        .try_push(node(claim_id, &operation, std::slice::from_ref(&source_hex)))
        .map_err(record_failed)?;

    let mut receipt =
        bridge_receipt(contract, source_claim_id, claim_id, operation, propagation.is_some());
    receipt.unresolved = with_source_assumptions(&receipt.unresolved, source.claim);
    Ok(BridgedClaim {
        claim: envelope,
        contract: contract.clone(),
        contract_identity,
        source_claim_id,
        source_value,
        value: applied.value,
        value_kind: contract.target_value,
        mapping: contract.mapping.kind(),
        fit: applied.fit,
        transported: support.transported,
        propagation,
        provenance,
        receipt,
    })
}

/// The derivation receipt: what is retained, what the bridge did not
/// establish, which declared assumptions stay unresolved, and what the derived
/// claim cannot offer.
fn bridge_receipt(
    contract: &BridgeContract,
    source_claim_id: SemanticDigest,
    claim_id: SemanticDigest,
    operation: String,
    propagated: bool,
) -> HandoffReceipt {
    let mut unresolved: Vec<Arc<str>> = contract
        .assumptions
        .iter()
        .map(|assumption| Arc::<str>::from(format!("assumption:{}", assumption.id)))
        .collect();
    if let Some(premise) = &contract.transport {
        unresolved.push(Arc::from(format!("transportability:{}", premise.id)));
    }
    let mut retained =
        vec![Arc::from("claim.envelope"), Arc::from("parents"), Arc::from("provenance")];
    if contract.mapping_uncertainty.is_some() {
        retained.push(Arc::from("mapping_uncertainty"));
    }
    if contract.source_dependence.is_some() {
        retained.push(Arc::from("source_dependence"));
    }
    if contract.estimand_bridge.is_some() {
        retained.push(Arc::from("estimand_bridge"));
    }
    // A propagated variance is retained as an uncalibrated spread; what is not established
    // is then a calibrated uncertainty, not the propagation itself.
    let mut omitted = vec![Arc::from("identification"), Arc::from("support")];
    if propagated {
        retained.push(Arc::from("propagated_variance"));
        omitted.push(Arc::from("calibrated_uncertainty"));
    } else {
        omitted.push(Arc::from("uncertainty"));
    }
    HandoffReceipt::new(
        source_claim_id,
        Some(claim_id),
        "scientific_bridge",
        operation,
        retained,
        omitted,
        unresolved,
        [
            Arc::from("interval"),
            Arc::from("posterior"),
            Arc::from("joint_law"),
            Arc::from("accept_as_identified"),
        ],
    )
}

/// The identity layers of a bridged claim.
///
/// The target layer is the bridged question (the target quantity and class
/// under this contract). The identification, observation, inference binding
/// and data snapshot are the source's: the bridge adds assumptions, not data,
/// so evidence sharing with the source stays detectable. The program identity
/// is unavailable, as for any claim whose products were not prepared.
pub(super) fn bridged_identities(
    contract: &BridgeContract,
    contract_identity: SemanticDigest,
    source: &ContractIdentities,
) -> ContractIdentities {
    let mut target = CanonicalWriter::new(TAG_TARGET);
    target.word(BRIDGE_CLAIM_IDENTITY_VERSION).word(contract.target.class.tag());
    contract.target.quantity.write_canonical(&mut target);
    target.bytes(contract_identity.as_bytes());
    ContractIdentities::new(
        SemanticDigest::from_bytes(target.finish()),
        source.identification,
        source.identification_product,
        None,
        source.inference_binding,
        source.observation,
        source.data_snapshot,
    )
}

/// The domains of a bridged claim: nothing is identified, supported or evaluated for the
/// target quantity. A source's evaluated status is about the source quantity and stays on the
/// source claim, which a bridged claim names but does not restate.
#[must_use]
pub const fn bridged_domains() -> ClaimDomains {
    ClaimDomains::new(DomainStatus::Unknown, DomainStatus::Unknown, DomainStatus::Unknown)
}

/// Identifier of the obligation that stands for a source claim whose assumptions the bridge
/// could not read (an unavailable slot): the bridged claim rests on them unseen.
pub const SOURCE_ASSUMPTIONS_UNAVAILABLE: &str = "bridge_source_assumptions_unavailable";

/// The unresolved obligations of the source claim, which the bridged claim rests on as well,
/// or one obligation standing for them when the source's assumption slot is unavailable.
#[must_use]
pub fn source_obligations(source: &ClaimEnvelope) -> Vec<ObligationRecord> {
    match &source.reasoning.assumptions {
        SlotAvailability::Available(slot) => {
            slot.obligations.iter().filter(|record| record.is_unresolved()).cloned().collect()
        }
        SlotAvailability::Unavailable { .. } => vec![source_assumptions_unavailable()],
    }
}

/// The obligation that stands for source assumptions the bridge cannot read.
pub(super) fn source_assumptions_unavailable() -> ObligationRecord {
    ObligationRecord::new(
        SOURCE_ASSUMPTIONS_UNAVAILABLE,
        ObligationScope::Program,
        AssumptionSource::UserDeclared,
        ObligationKind::CheckNotRun,
        AssumptionStatus::Declared,
        "the source claim's assumptions were not available to the bridge",
    )
}

/// The obligation of a transportability premise, bound to the target quantity.
pub(super) fn transport_obligation(
    contract: &BridgeContract,
    premise: &TransportabilityPremise,
) -> ObligationRecord {
    let mut record = ObligationRecord::new(
        format!("bridge_transport:{}", premise.id),
        bridge_scope(contract, "bridge_transport"),
        AssumptionSource::UserDeclared,
        ObligationKind::UserAssertion,
        AssumptionStatus::Declared,
        premise.statement.as_str(),
    );
    record.evidence = premise.evidence.as_deref().map(Arc::from);
    record
}

/// `unresolved` followed by each unresolved source obligation, as `source_assumption:<id>`.
#[must_use]
pub fn with_source_assumptions(unresolved: &[Arc<str>], source: &ClaimEnvelope) -> Arc<[Arc<str>]> {
    let mut out = unresolved.to_vec();
    for record in source_obligations(source) {
        let item: Arc<str> = Arc::from(format!("source_assumption:{}", record.id));
        if !out.contains(&item) {
            out.push(item);
        }
    }
    out.into()
}

/// Reasoning slots of a bridged claim: nothing is established for the target
/// quantity beyond the declared assumptions, which are listed as unresolved, and
/// the source's own unresolved obligations, which the bridged claim rests on too.
fn bridged_reasoning(
    contract: &BridgeContract,
    propagation: Option<&PointPropagation>,
    source: &ClaimEnvelope,
) -> ReasoningView {
    let mut obligations: Vec<ObligationRecord> =
        contract.assumptions.iter().map(|assumption| obligation(contract, assumption)).collect();
    if let Some(premise) = &contract.transport {
        obligations.push(transport_obligation(contract, premise));
    }
    obligations.extend(passed_on_source_obligations(contract, source.claim_id, source));
    ReasoningView::new(
        SlotAvailability::unavailable("bridge_assumptions_declared"),
        SlotAvailability::unavailable("bridge_support_not_established"),
        bridged_uncertainty(contract, propagation),
        SlotAvailability::Available(AssumptionSlot::new(obligations)),
    )
}

/// Mapping uncertainty and source dependence stay on the claim when the
/// contract declares them. The mapping variance is the sampling variance of the
/// estimated intercept and slope, so it is labelled sampling, not parameter. Neither declaration is invented when it is absent,
/// and an absent dependence is recorded as omitted rather than as independence.
///
/// A propagated variance is a further recorded component, labelled as an uncalibrated
/// spread whose calibration is `not_measured`; it is never an interval.
fn bridged_uncertainty(
    contract: &BridgeContract,
    propagation: Option<&PointPropagation>,
) -> SlotAvailability<UncertaintySlot> {
    if contract.mapping_uncertainty.is_none() && contract.source_dependence.is_none() {
        return SlotAvailability::unavailable("bridge_uncertainty_not_propagated");
    }
    let mapping = match &contract.mapping_uncertainty {
        Some(uncertainty) => UncertaintyComponent::new(
            UncertaintySource::Sampling,
            format!("mapping_variance:{}", uncertainty.id),
            false,
        ),
        None => UncertaintyComponent::new(UncertaintySource::Sampling, "mapping_variance", true),
    };
    let mut components = vec![
        mapping,
        UncertaintyComponent::new(
            UncertaintySource::Sampling,
            "source_dependence",
            contract.source_dependence.is_none(),
        ),
    ];
    if propagation.is_some() {
        components.push(UncertaintyComponent::new(
            UncertaintySource::Sampling,
            "source_standard_error",
            false,
        ));
        components.push(UncertaintyComponent::new(
            UncertaintySource::Sampling,
            format!(
                "propagated_variance:{}:calibration_{}",
                super::contract::POINT_PROPAGATION_LABEL,
                super::contract::POINT_PROPAGATION_CALIBRATION
            ),
            false,
        ));
    }
    SlotAvailability::Available(UncertaintySlot::new(components))
}

impl BridgedClaim {
    /// The bridge kind.
    #[must_use]
    pub const fn kind(&self) -> BridgeKind {
        self.contract.kind
    }

    /// The declared assumptions.
    #[must_use]
    pub fn assumptions(&self) -> &[BridgeAssumption] {
        &self.contract.assumptions
    }

    /// Check the claim carries the kind of object a consumer requires.
    ///
    /// A bridged claim is a mean. A consumer that needs a predictive law, a
    /// posterior, an identified set or a joint outcome law is refused: no
    /// bridge relaxes the rule that these are not interchangeable.
    ///
    /// # Errors
    /// `bridge_substitution_refused` naming the held and requested kinds.
    pub fn require_value_kind(&self, requested: ValueKind) -> Result<(), BridgeRefusal> {
        super::refusal::require_value_kind(requested, self.value_kind)
    }

    /// An unscoped request for an interval, posterior or joint law of a bridged
    /// claim. The claim itself carries one mean and no uncertainty; the interval of
    /// the bridged value is built from the source claim's declared standard error and
    /// the mapping's own estimation uncertainty by the layer that holds the coverage
    /// records (`antecedent_io::bridge_interval`).
    ///
    /// # Errors
    /// Always `route_not_supported` with `scientific_bridge.interval_not_supported`.
    pub fn request_interval(&self) -> Result<(), BridgeRefusal> {
        Err(interval_not_supported())
    }

    /// Freshness of the bridged claim given the freshness of its source.
    ///
    /// A bridged claim rests on its source: a withdrawn or superseded source
    /// makes it inapplicable, and the receiver's snapshot is the source's.
    /// The bridged claim was valid for its snapshot exactly when its source was
    /// (`historically_valid` is the source's); retirement only changes applicability.
    /// A withdrawn source withdraws the bridged claim, so a receiver reads a
    /// withdrawal, never a recomputation; a superseded source names no successor
    /// for the bridged claim, which must be derived again.
    #[must_use]
    pub fn freshness(&self, source: &ClaimFreshness) -> ClaimFreshness {
        let retired = source.withdrawn || source.superseded_by.is_some();
        ClaimFreshness {
            historically_valid: source.historically_valid,
            currently_applicable: if retired { Some(false) } else { source.currently_applicable },
            locally_ready: source.locally_ready,
            superseded_by: None,
            withdrawn: source.withdrawn,
            as_of_snapshot: source.as_of_snapshot,
        }
    }
}

#[cfg(test)]
mod identity_prefix_tests {
    use super::{
        PointPropagation, SemanticDigest, bridged_claim_id, bridged_claim_id_with_propagation,
    };
    use crate::bridge::SourceMappingDependence;

    #[test]
    fn plain_and_propagated_claim_identities_keep_their_golden_bytes() {
        let contract = SemanticDigest::from_bytes([0x11; 32]);
        let source = SemanticDigest::from_bytes([0x22; 32]);
        let propagation = PointPropagation {
            construction: "affine_delta_method",
            source_value: 1.0,
            source_standard_error: 0.25,
            plug_in_value: 0.0,
            mean: -0.0,
            variance: 0.5,
            mapping_uncertainty: None,
            dependence: SourceMappingDependence::Independent { evidence: "test".into() },
            nonlinear: None,
        };
        assert_eq!(
            bridged_claim_id(contract, source).to_hex(),
            "b281becf0b194644b3eaeac085c37bcc469627dbb9d4d24676e3804dc2205d5e"
        );
        assert_eq!(
            bridged_claim_id_with_propagation(contract, source, &propagation).to_hex(),
            "4d0f72863257d0ed09ee01c4a8ff0608a8fff7985a422384be3d4e626ff3001e"
        );
    }
}
