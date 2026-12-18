//! Node verifiers for the composition bundle.
//!
//! [`crate::composition_bundle`] decodes embedded nodes only through the
//! [`NodeVerifier`] registered for their [`NodeKind`]. This module supplies one
//! verifier per portable artifact kind, [`standard_consumer`] registering them
//! all, and the shared [`describe_artifact`] a bundle builder uses to read an
//! artifact's identity and binding facts from its bytes.
//!
//! # What a verifier does
//!
//! Each verifier decodes the artifact through that artifact's own consumer (the
//! container reader, the digest and lineage recomputation, the replay of a stored
//! table), recomputes its identity from the decoded content and publishes the
//! binding facts the bundle cross-checks across edges. The facts are read from the
//! decoded artifact's fields, never from text a producer wrote next to it:
//!
//! * a **source** (a distribution or an external claim) publishes
//!   `quantity_digest` over its whole coordinate set, `graph_or_snapshot`, its
//!   `law` and its `trust`; an external claim also publishes `request_fingerprint`
//!   and `evidence_digest`;
//! * a **consumer** (a decision, a sensitivity artifact, a ranking) publishes the
//!   coordinates it reads in `quantity_coordinates` and is refused when its
//!   sources do not carry them, and publishes `requires_law` when its functional
//!   needs an aligned joint law;
//! * a decision result rests on a decision contract and on draws or means by
//!   digest: the result is verified against the contract and the source nodes
//!   upstream of it, so replacing either upstream node, even with a resealed and
//!   self-consistent artifact, fails the dependent node at a named stage.
//!
//! Only a joint distribution publishes the aligned joint law. An external claim is
//! a finite response grid: it publishes `law = mean_only` and trust
//! `externally_attested`, upgraded to `verified_extension` only when the artifact
//! retains its exact-request verification receipt.
//!
//! # Retained identity
//!
//! An artifact's own consumer wants an identity the consumer retained
//! independently of the bytes. Inside a bundle that identity is the node's declared
//! identity, which the bundle's Merkle chain covers and the consumer's retained
//! bundle identity anchors: a verifier recomputes the identity from the decoded
//! content and the bundle refuses a node whose recomputation differs.

mod artifact_inspection;
mod cohort_source_inspection;
mod compact_model_inspection;
mod incidence_source_inspection;
mod ledger_pool_inspection;
mod replay_inspection;

#[doc(hidden)]
pub use artifact_inspection::describe_checked_distribution;
pub use artifact_inspection::{evidence_relationship_bytes, mean_decision_bytes, mean_source_of};
use artifact_inspection::{
    inspect_contract, inspect_distribution, inspect_external_claim, inspect_inverse,
    inspect_ranking, inspect_relationship, inspect_repair, inspect_result, inspect_rollout,
    inspect_sensitivity,
};
#[doc(hidden)]
pub use cohort_source_inspection::CohortDecisionSourceVerifier;
#[doc(hidden)]
pub use compact_model_inspection::require_compact_model_refit_inputs;
#[doc(hidden)]
pub use ledger_pool_inspection::{EvidenceLedgerVerifier, consume_ledger_for_bundle};
use ledger_pool_inspection::{LedgerPooledResultVerifier, inspect_ledger, inspect_selected};

use replay_inspection::{
    inspect_frozen_scores, inspect_observation_query, inspect_propagation_chain,
    inspect_recalculation_receipt, inspect_scientific_bridge,
};

use std::collections::BTreeMap;
use std::io::Cursor;

use antecedent_contract::ScientificQuantity;
use antecedent_core::{CanonicalWriter, ExecutionContext, blake3_hex};
use antecedent_io_core::cohort_decision::COHORT_DECISION_ARTIFACT_KIND;
use antecedent_io_core::convert::{from_cbor, to_cbor};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionMetadata, DistributionTrust, DrawAlignment,
    MAX_DISTRIBUTION_ARTIFACT_BYTES,
};
use antecedent_io_core::error::IoError;
use antecedent_io_core::evidence_ledger_artifact::EVIDENCE_LEDGER_ARTIFACT_FEATURE;
use antecedent_io_core::external_claim_artifact::{
    ExternalClaimArtifact, ExternalClaimMetadata, ExternalClaimTrust,
    MAX_EXTERNAL_CLAIM_ARTIFACT_BYTES,
};
use antecedent_io_core::observation_query_artifact::ObservationQueryArtifactWire;
use antecedent_io_core::pag_identification::{
    PagIdError, PagIdentificationArtifact, PagIdentificationProof, PagReplayError,
};
use antecedent_io_core::propagation_chain_record::PropagationChainRecordWire;
use antecedent_io_core::quantity_wire::ScientificQuantityWire;
use antecedent_io_core::reader::ArtifactReader;
use antecedent_io_core::sensitivity_artifact::{
    MAX_SENSITIVITY_ARTIFACT_BYTES, SensitivityArtifact,
};
use antecedent_io_core::wire::ArtifactKind;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::composition_bundle::{
    BundleConsumer, BundleStage, EvidenceRelationship, FACT_EVIDENCE_DIGEST, FACT_LAW,
    FACT_QUANTITY_DIGEST, FACT_REQUEST, FACT_REQUIRES_LAW, FACT_SNAPSHOT, FACT_TRUST, LAW_JOINT,
    LAW_MEAN_ONLY, NodeFailure, NodeKind, NodeVerifier, UpstreamNode, VerifiedNode,
};
use crate::decision_artifact::{
    DecisionContractArtifact, DecisionResultArtifact, MAX_DECISION_ARTIFACT_BYTES,
    mean_result_to_bytes, mean_source_digest, source_digest,
};
use crate::decision_contract::{DecisionContract, SourceRepresentation};
use crate::decision_eval::{DecisionEvalError, MeanSource, evaluate_contract_on_means};
use crate::decision_robust_artifact::{
    AdmissibleContractArtifact, ExternalTrustLimit, RobustResultArtifact,
};
use crate::decision_structural_artifact::StructuralResultArtifact;
use crate::design_ranking_artifact::{
    ConsumeExpectation, DESIGN_RANKING_ARTIFACT_KIND, DesignRankingArtifactError,
    MAX_DESIGN_RANKING_ARTIFACT_BYTES, consume as consume_ranking,
};
use crate::inverse_query_artifact::{
    INVERSE_QUERY_ARTIFACT_FEATURE, InverseQueryArtifact, MAX_INVERSE_QUERY_ARTIFACT_BYTES,
};
use crate::ledger_pool_selection::LedgerPoolSelection;
use crate::repair_artifact::{
    REPAIR_ARTIFACT_KIND, RepairArtifactError, RepairConsumeLimits, RepairReportArtifact,
};
use crate::signal::SignalTrustLabel;
use crate::source_projection_artifact::SourceProjectionArtifact;

/// Fact key: the coordinates a node reads or carries, as a sorted comma-joined
/// list of per-coordinate digests.
pub const FACT_COORDINATES: &str = "quantity_coordinates";
/// Fact key: the digest of the draws a distribution holds (the digest a decision
/// result retains of its source).
pub const FACT_SOURCE_DIGEST: &str = "source_digest";
/// Fact key: the digest of the mean source an external claim yields (the digest a
/// point-only decision result retains of its source).
pub const FACT_MEAN_SOURCE: &str = "mean_source_digest";
/// Fact key: `provider|snapshot|request` an external claim answered.
pub const FACT_PROVIDER_BINDING: &str = "provider_binding";
/// Fact key: `true` when the node's functional cannot be answered from a mean.
pub const FACT_REQUIRES_DISTRIBUTION: &str = "requires_distribution";
/// Fact value of [`FACT_LAW`]: independently sampled marginals, no pairing.
pub const LAW_MARGINAL: &str = "marginal_draw";
/// Fact value of [`FACT_TRUST`]: a supplier assertion only.
pub const TRUST_ATTESTED: &str = "externally_attested";
/// Fact value of [`FACT_TRUST`]: the exact request passed object-level
/// verification and the artifact retains the receipt.
pub const TRUST_VERIFIED: &str = "verified_extension";
/// Fact value of [`FACT_TRUST`]: a natively supported route.
pub const TRUST_NATIVE: &str = "native_supported";
/// Fact value of [`FACT_TRUST`]: no provider verification claim.
pub const TRUST_UNVERIFIED: &str = "unverified";

/// Node kinds that have an embedded-artifact verifier, in registration order.
pub const VERIFIABLE_KINDS: [NodeKind; 29] = [
    NodeKind::CausalContract,
    NodeKind::Attestation,
    NodeKind::QuantityCoordinates,
    NodeKind::Transformation,
    NodeKind::Distribution,
    NodeKind::DelayedEntryIncidenceResult,
    NodeKind::DelayedEntrySurvivalBandResult,
    NodeKind::CompactFittedEffectModel,
    NodeKind::CohortDecisionSource,
    NodeKind::IntegratedScheduleEvidence,
    NodeKind::IntegratedScheduleDecision,
    NodeKind::EvidenceLedger,
    NodeKind::LedgerPooledResult,
    NodeKind::LongitudinalRegimeResult,
    NodeKind::PagIdentification,
    NodeKind::ExternalClaim,
    NodeKind::DecisionContract,
    NodeKind::DecisionResult,
    NodeKind::Sensitivity,
    NodeKind::StudyRanking,
    NodeKind::Rollout,
    NodeKind::InverseQuery,
    NodeKind::RepairReport,
    NodeKind::EvidenceRelationship,
    NodeKind::RecalculationReceipt,
    NodeKind::FrozenScores,
    NodeKind::ObservationQuery,
    NodeKind::ScientificBridge,
    NodeKind::PropagationChain,
];

const KIND_DISTRIBUTION: &str = "joint_distribution_v1";
const KIND_EXTERNAL_CLAIM: &str = "external_response_claim_v1";
const KIND_CONTRACT: &str = "decision_contract_v1";
const KIND_ADMISSIBLE: &str = "admissible_decision_contract_v1";
const KIND_RESULT: &str = "decision_result_v1";
const KIND_ROBUST: &str = "robust_decision_result_v1";
const KIND_STRUCTURAL: &str = "decision_structural_result_v1";
const KIND_SENSITIVITY: &str = "sensitivity_decision_v1";
const KIND_SCIENTIFIC_BRIDGE: &str = "scientific_bridge_v1";
const MAX_SNIFF_BYTES: usize = 64 * 1024 * 1024;
const MAX_VALUES: usize = 256;
const RELATIONSHIP_MAGIC: &str = "evidence_relationship_v1";

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn failure(stage: BundleStage, reason: impl Into<String>) -> NodeFailure {
    NodeFailure { stage, reason: reason.into() }
}

/// Stage an artifact that does not decode or verify fails at: a value-bearing
/// artifact was altered, any other was swapped.
const fn default_stage(kind: NodeKind) -> BundleStage {
    match kind {
        NodeKind::QuantityCoordinates
        | NodeKind::DelayedEntryIncidenceResult
        | NodeKind::DelayedEntrySurvivalBandResult
        | NodeKind::LongitudinalRegimeResult
        | NodeKind::DecisionResult
        | NodeKind::Sensitivity
        | NodeKind::StudyRanking
        | NodeKind::InverseQuery
        | NodeKind::ObservationQuery
        | NodeKind::ScientificBridge
        | NodeKind::PropagationChain => BundleStage::TamperedQuantity,
        _ => BundleStage::SwappedEvidence,
    }
}

fn io_failure(kind: NodeKind, error: &IoError) -> NodeFailure {
    let stage = match error {
        IoError::TooLarge => BundleStage::Oversized,
        IoError::UnsupportedVersion { .. } | IoError::UnsupportedFormat { .. } => {
            BundleStage::IncompatibleVersion
        }
        _ => default_stage(kind),
    };
    failure(stage, error.to_string())
}

fn digest_parts(parts: &[&str]) -> String {
    let mut hasher = CanonicalWriter::new("antecedent.composition_verifiers.v1");
    // The parts are in their stated order and end the stream, each framed by its length,
    // so no count is needed.
    hasher.ordered_items_uncounted(parts, |hasher, part| {
        hasher.text(part);
    });
    hasher.finish_hex()
}

fn open(bytes: &[u8], limit: usize) -> Result<ArtifactReader<Cursor<&[u8]>>, IoError> {
    if bytes.len() > limit {
        return Err(IoError::TooLarge);
    }
    ArtifactReader::open_seek(Cursor::new(bytes))
}

/// Decode the first section of a container as CBOR, refusing an oversized
/// section before any allocation.
fn first_section<T: DeserializeOwned>(bytes: &[u8], limit: usize) -> Result<T, IoError> {
    let mut reader = open(bytes, limit)?;
    let Some(section) = reader.manifest().sections.first() else {
        return Err(IoError::Convert("the artifact has no sections".into()));
    };
    if section.uncompressed_size > limit as u64 {
        return Err(IoError::TooLarge);
    }
    let id = section.id.clone();
    let loaded = reader.load_section(&id)?;
    from_cbor(loaded.as_bytes())
}

/// The artifact kind label of a container.
fn container_label(bytes: &[u8], limit: usize) -> Result<String, IoError> {
    let reader = open(bytes, limit)?;
    match &reader.manifest().artifact_kind {
        ArtifactKind::Other(name) => Ok(name.clone()),
        _ => Err(IoError::Convert("not a composition-bundle artifact kind".into())),
    }
}

/// Digest over every section of a container (not its artifact id or library
/// version), for an artifact that carries no identity of its own. Call it only
/// after the artifact's own consumer accepted the bytes.
fn content_identity(tag: &str, bytes: &[u8], limit: usize) -> Result<String, IoError> {
    let mut reader = open(bytes, limit)?;
    let ids: Vec<String> = reader.manifest().sections.iter().map(|s| s.id.clone()).collect();
    let mut hasher = CanonicalWriter::new("antecedent.composition_verifiers.content.v1");
    hasher.text(tag);
    // The sections are the rest of the stream, each framed by its own lengths.
    let mut digests = Vec::with_capacity(ids.len());
    for id in ids {
        let section = reader.load_section(&id)?;
        let digest = blake3_hex(section.as_bytes());
        digests.push((id, digest));
    }
    hasher.ordered_items_uncounted(&digests, |hasher, (id, digest)| {
        hasher.text(id).text(digest);
    });
    Ok(hasher.finish_hex())
}

/// Canonical bundle fact identifying one scientific quantity.
#[doc(hidden)]
#[must_use]
pub fn coordinate_id(quantity: &ScientificQuantityWire) -> String {
    let mut writer = CanonicalWriter::new("antecedent.composition_verifiers.coordinate.v2");
    writer.word(u64::from(quantity.version));
    for field in [
        &quantity.variable_id,
        &quantity.variable_name,
        &quantity.role,
        &quantity.units,
        &quantity.population_id,
        &quantity.regime_id,
        &quantity.functional_id,
        &quantity.transform_id,
    ] {
        writer.text(field);
    }
    writer.word(u64::from(quantity.horizon));
    let conditions: Vec<(&str, &str)> = quantity
        .conditioning
        .iter()
        .map(|condition| (condition.variable_id.as_str(), condition.value_id.as_str()))
        .collect();
    writer.sorted_set(conditions, |writer, (variable_id, value_id)| {
        writer.text(variable_id).text(value_id);
    });
    writer.finish_hex()
}

fn coordinate_ids<'a>(
    quantities: impl IntoIterator<Item = &'a ScientificQuantityWire>,
) -> Vec<String> {
    antecedent_core::canonical_order::set(quantities.into_iter().map(coordinate_id).collect())
}

fn publish(facts: &mut BTreeMap<String, String>, key: &str, value: impl Into<String>) {
    facts.insert(key.to_owned(), value.into());
}

fn publish_coordinates(facts: &mut BTreeMap<String, String>, ids: &[String], whole_set: bool) {
    publish(facts, FACT_COORDINATES, ids.join(","));
    if whole_set {
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        publish(facts, FACT_QUANTITY_DIGEST, digest_parts(&refs));
    }
}

fn contract_coordinates(contract: &DecisionContract) -> Vec<String> {
    let wires: Vec<ScientificQuantityWire> = contract
        .actions
        .iter()
        .flat_map(|action| action.inputs.iter())
        .map(ScientificQuantityWire::from)
        .collect();
    coordinate_ids(&wires)
}

/// Publish what the contract's functional needs of a source: a mean is enough or
/// it is not, and whether an aligned joint law is the only representation.
fn publish_requirement(
    contract: &DecisionContract,
    facts: &mut BTreeMap<String, String>,
) -> Result<(), NodeFailure> {
    let requirement = contract
        .source_requirement()
        .map_err(|e| failure(BundleStage::TamperedQuantity, format!("{e:?}")))?;
    let Some(requirement) = requirement else {
        return Ok(());
    };
    if !requirement.any_of.contains(&SourceRepresentation::Mean) {
        publish(facts, FACT_REQUIRES_DISTRIBUTION, "true");
    }
    let joint_only = !requirement.any_of.is_empty()
        && requirement.any_of.iter().all(|r| *r == SourceRepresentation::JointDraws);
    if joint_only {
        publish(facts, FACT_REQUIRES_LAW, LAW_JOINT);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Inspection: decode one artifact on its own
// ---------------------------------------------------------------------------

/// A receipt of an external callback a result retains.
struct ReceiptInfo {
    provider_id: String,
    snapshot_id: String,
    request: String,
    verified: bool,
}

/// What an artifact's own consumer established, before any upstream is consulted.
#[derive(Default)]
struct Inspected {
    identity: String,
    facts: BTreeMap<String, String>,
    values: Vec<(String, f64)>,
    /// Identity of the decision contract the artifact is bound to.
    contract: Option<String>,
    /// The contract must be an upstream node (a result), not merely agree with one.
    contract_required: bool,
    /// Full decision fingerprint checked by native mean-source replay.
    transport_decision_fingerprint: Option<String>,
    /// Digests of the draws or means the artifact rests on.
    sources: Vec<String>,
    /// Every digest in `sources` must be an upstream node's (a single-source
    /// result); otherwise each upstream distribution must be one of `sources`.
    sources_must_be_upstream: bool,
    /// The artifact inherits the contract's coordinate and law requirements.
    bound_to_contract: bool,
    receipts: Vec<ReceiptInfo>,
    /// For an evidence relationship: relationship, left and right node ids.
    relationship: Option<(EvidenceRelationship, String, String)>,
}

fn push_value(values: &mut Vec<(String, f64)>, key: String, value: f64) {
    if values.len() < MAX_VALUES && value.is_finite() {
        values.push((key, value));
    }
}

fn trust_label(trust: DistributionTrust) -> &'static str {
    match trust {
        DistributionTrust::NativeSupported => TRUST_NATIVE,
        DistributionTrust::ExternalAttested => TRUST_ATTESTED,
        DistributionTrust::VerifiedExtension => TRUST_VERIFIED,
        DistributionTrust::Unverified => TRUST_UNVERIFIED,
    }
}

fn inspect(kind: NodeKind, bytes: &[u8]) -> Result<Inspected, NodeFailure> {
    match kind {
        NodeKind::CausalContract
        | NodeKind::Attestation
        | NodeKind::QuantityCoordinates
        | NodeKind::Transformation => {
            let artifact = SourceProjectionArtifact::inspect(bytes)
                .map_err(|error| io_failure(kind, &error))?;
            let described = projection_node_description(kind, &artifact, &[])?;
            Ok(Inspected {
                identity: described.identity,
                facts: described.facts,
                values: described.values,
                ..Inspected::default()
            })
        }
        NodeKind::Distribution => inspect_distribution(bytes),
        NodeKind::DelayedEntryIncidenceResult => incidence_source_inspection::inspect(bytes),
        NodeKind::DelayedEntrySurvivalBandResult => {
            incidence_source_inspection::inspect_band(bytes)
        }
        NodeKind::CompactFittedEffectModel => compact_model_inspection::inspect(bytes),
        NodeKind::CohortDecisionSource => {
            cohort_source_inspection::inspect(bytes, &ExecutionContext::production_default(0))
        }
        NodeKind::EvidenceLedger => inspect_ledger(bytes, &ExecutionContext::production_default(0)),
        NodeKind::LedgerPooledResult => inspect_selected(bytes),
        NodeKind::LongitudinalRegimeResult => inspect_longitudinal_regime(bytes),
        NodeKind::PagIdentification => inspect_pag_identification(bytes),
        NodeKind::IntegratedScheduleEvidence | NodeKind::IntegratedScheduleDecision => {
            use crate::intervention_schedule_decision::artifact;
            let verified = if kind == NodeKind::IntegratedScheduleEvidence {
                artifact::inspect_evidence(bytes)?
            } else {
                artifact::inspect_terminal(bytes)?
            };
            Ok(Inspected {
                identity: verified.identity,
                facts: verified.facts,
                values: verified.values,
                ..Inspected::default()
            })
        }
        NodeKind::ExternalClaim => inspect_external_claim(bytes),
        NodeKind::DecisionContract => inspect_contract(bytes),
        NodeKind::DecisionResult => inspect_result(bytes),
        NodeKind::Sensitivity => inspect_sensitivity(bytes),
        NodeKind::StudyRanking => inspect_ranking(bytes),
        NodeKind::Rollout => inspect_rollout(bytes),
        NodeKind::InverseQuery => inspect_inverse(bytes),
        NodeKind::RepairReport => inspect_repair(bytes),
        NodeKind::EvidenceRelationship => inspect_relationship(bytes),
        NodeKind::RecalculationReceipt => inspect_recalculation_receipt(bytes),
        NodeKind::FrozenScores => inspect_frozen_scores(bytes),
        NodeKind::ObservationQuery => inspect_observation_query(bytes),
        NodeKind::ScientificBridge => inspect_scientific_bridge(bytes),
        NodeKind::PropagationChain => inspect_propagation_chain(bytes),
        other => Err(failure(
            BundleStage::UnknownNodeKind,
            format!("no verifier is registered for kind `{}`", other.as_str()),
        )),
    }
}

fn inspect_longitudinal_regime(bytes: &[u8]) -> Result<Inspected, NodeFailure> {
    let kind = NodeKind::LongitudinalRegimeResult;
    if bytes.len() > MAX_SNIFF_BYTES {
        return Err(failure(
            BundleStage::Oversized,
            "longitudinal regime artifact exceeds size bound",
        ));
    }
    let consumed = antecedent_io_core::replay_analysis_result(bytes)
        .map_err(|error| io_failure(kind, &error))?;
    if !consumed.acceptance.accepts_as_claim() {
        let missing_source =
            consumed.acceptance.unresolved.iter().any(|reason| {
                reason.as_ref() == "dependencies.checked_longitudinal_regime_operation"
            });
        return Err(failure(
            if missing_source {
                BundleStage::CallbackUnavailable
            } else {
                BundleStage::TamperedQuantity
            },
            format!("longitudinal regime replay: {:?}", consumed.acceptance.unresolved),
        ));
    }
    let (antecedent_io_core::CausalQueryWire::LongitudinalRegime(query), Some(fit), Some(contract)) =
        (&consumed.body.query, &consumed.body.longitudinal_regime, &consumed.contract)
    else {
        return Err(failure(
            BundleStage::SwappedEvidence,
            "the artifact is not a longitudinal regime result",
        ));
    };
    let Some(claim) = contract.claim.as_ref() else {
        return Err(failure(
            BundleStage::SwappedEvidence,
            "a replayed longitudinal interval is required",
        ));
    };
    if (fit.value_interval_95.is_none() && fit.schedule_family.is_none())
        || !(query.periods == 4 && query.method == "sequential_dr"
            || query.periods == 2
                && matches!(
                    query.method.as_str(),
                    "fitted_g_formula" | "compare_schedules" | "learn_schedule"
                ))
    {
        return Err(failure(
            BundleStage::SwappedEvidence,
            "a source-backed longitudinal interval family is required",
        ));
    }
    let digest = |bytes| antecedent_core::SemanticDigest::from_bytes(bytes).to_hex();
    let mut inspected = Inspected { identity: digest(claim.claim_id), ..Inspected::default() };
    publish(&mut inspected.facts, FACT_SNAPSHOT, digest(contract.identities.data_snapshot));
    publish(&mut inspected.facts, FACT_REQUEST, digest(contract.identities.target));
    publish(&mut inspected.facts, "program_identity", digest(contract.identities.program));
    publish(&mut inspected.facts, "calibration", claim.calibration.status.as_str());
    publish(&mut inspected.facts, "inference_scope", fit.uncertainty.clone());
    push_value(&mut inspected.values, "regime_value".into(), fit.value);
    if let Some([lo, hi]) = fit.value_interval_95 {
        push_value(&mut inspected.values, "lower_95".into(), lo);
        push_value(&mut inspected.values, "upper_95".into(), hi);
    }
    if let Some(family) = &fit.schedule_family {
        publish_schedule_family(&mut inspected, family, claim);
    }
    Ok(inspected)
}

fn publish_schedule_family(
    inspected: &mut Inspected,
    family: &antecedent_io_core::analysis_result_artifact::LongitudinalScheduleResultWire,
    claim: &antecedent_io_core::ClaimSectionWire,
) {
    for contrast in &family.contrasts {
        let key = format!("schedule.{}.versus.{}", contrast.schedule, contrast.reference);
        push_value(&mut inspected.values, format!("{key}.difference"), contrast.difference);
        push_value(&mut inspected.values, format!("{key}.lower_95"), contrast.interval[0]);
        push_value(&mut inspected.values, format!("{key}.upper_95"), contrast.interval[1]);
    }
    if let Some(learning) = &family.learning {
        if let Some(basis) = &claim.calibration.basis {
            publish(
                &mut inspected.facts,
                "selected_value.calibration_functional",
                basis.key.functional.clone(),
            );
        }
        if let Some(calibration) = claim.calibration.secondary.first() {
            publish(&mut inspected.facts, "optimum_set.calibration", calibration.status.as_str());
            if let Some(basis) = &calibration.basis {
                publish(
                    &mut inspected.facts,
                    "optimum_set.calibration_functional",
                    basis.key.functional.clone(),
                );
            }
            if let Some(record_id) = &calibration.record_id {
                publish(&mut inspected.facts, "optimum_set.calibration_record", record_id.clone());
            }
        } else {
            publish(
                &mut inspected.facts,
                "optimum_set.calibration",
                antecedent_io_core::contract_section::CalibrationStatus::NotMeasured.as_str(),
            );
        }
        push_value(
            &mut inspected.values,
            "selected_schedule".into(),
            f64::from(learning.selected_schedule),
        );
        publish(
            &mut inspected.facts,
            "optimum_set",
            learning.optimum_set.iter().map(u8::to_string).collect::<Vec<_>>().join(","),
        );
    }
}

fn inspect_pag_identification(bytes: &[u8]) -> Result<Inspected, NodeFailure> {
    let artifact =
        PagIdentificationArtifact::consume(bytes, None, &ExecutionContext::production_default(0))
            .map_err(|error| {
            let stage = match error {
                PagReplayError::Identification(PagIdError::Cancelled) => {
                    BundleStage::ExecutionCancelled
                }
                PagReplayError::Identification(
                    PagIdError::Budget(_) | PagIdError::Depth { .. } | PagIdError::Admission(_),
                ) => BundleStage::ResourceRefused,
                PagReplayError::Io(IoError::TooLarge) => BundleStage::Oversized,
                _ => BundleStage::SwappedEvidence,
            };
            failure(stage, error.to_string())
        })?;
    let status = match artifact.proof() {
        PagIdentificationProof::Identified { .. } => "identified",
        PagIdentificationProof::ResourceStop { .. } => "resource_stop",
        PagIdentificationProof::MarginalObstruction { .. } => "marginal_obstruction",
        PagIdentificationProof::ConditionalObstruction { .. } => "conditional_obstruction",
    };
    let facts = BTreeMap::from([
        ("pag_identification_status".into(), status.into()),
        ("pag_population".into(), artifact.problem().population.clone()),
    ]);
    Ok(Inspected { identity: artifact.identity().into(), facts, ..Inspected::default() })
}

/// Reconstruct a projection's portable binding facts and cross-check its original source.
/// This semantic inspection does not resolve missing native operations or issue authority.
#[doc(hidden)]
pub fn projection_node_description(
    kind: NodeKind,
    artifact: &SourceProjectionArtifact,
    upstream: &[UpstreamNode<'_>],
) -> Result<VerifiedNode, NodeFailure> {
    if artifact.node_kind() != kind {
        return Err(failure(
            BundleStage::SwappedEvidence,
            antecedent_core::reason_details::composition_bundle::SWAPPED_EVIDENCE,
        ));
    }
    let report = artifact.report();
    for parent in upstream {
        if parent
            .facts
            .get("source_projection_source")
            .is_some_and(|source| source != &report.source_digest)
        {
            return Err(failure(
                BundleStage::SwappedEvidence,
                antecedent_core::reason_details::composition_bundle::SWAPPED_EVIDENCE,
            ));
        }
        if parent.kind == NodeKind::ExternalClaim {
            let original = inspect_external_claim(artifact.original_bytes())?;
            if parent.identity != original.identity {
                return Err(failure(
                    BundleStage::SwappedEvidence,
                    antecedent_core::reason_details::composition_bundle::SWAPPED_EVIDENCE,
                ));
            }
        }
    }
    let mut facts = BTreeMap::from([
        ("source_projection_source".into(), report.source_digest.clone()),
        (FACT_SNAPSHOT.into(), report.snapshot.clone()),
        (FACT_LAW.into(), LAW_MEAN_ONLY.into()),
        (
            FACT_TRUST.into(),
            if artifact.is_native() { TRUST_UNVERIFIED.into() } else { report.trust.clone() },
        ),
        ("source_authentication_issued".into(), "false".into()),
        ("calibration_support_issued".into(), "false".into()),
    ]);
    publish_coordinates(&mut facts, &coordinate_ids(&report.quantities), true);
    let mut values = Vec::new();
    if let Some(actions) = report.output["actions"].as_array() {
        for action in actions {
            if let (Some(id), Some(value)) =
                (action["id"].as_str(), action["expected_utility"].as_f64())
            {
                push_value(&mut values, format!("{id}.expected_utility"), value);
            }
        }
    }
    Ok(VerifiedNode { identity: artifact.identity().into(), facts, values })
}

struct SourceProjectionVerifier(NodeKind);
impl NodeVerifier for SourceProjectionVerifier {
    fn kind(&self) -> NodeKind {
        self.0
    }
    fn verify(
        &self,
        _: &str,
        bytes: &[u8],
        upstream: &[UpstreamNode<'_>],
    ) -> Result<VerifiedNode, NodeFailure> {
        let artifact =
            SourceProjectionArtifact::inspect(bytes).map_err(|error| io_failure(self.0, &error))?;
        if artifact.is_native() {
            return Err(failure(
                BundleStage::CallbackUnavailable,
                antecedent_core::reason_details::composition_bundle::CALLBACK_UNAVAILABLE,
            ));
        }
        projection_node_description(self.0, &artifact, upstream)
    }
}

// ---------------------------------------------------------------------------
// Cross-checks against the upstream nodes
// ---------------------------------------------------------------------------

fn source_digest_of<'a>(node: &UpstreamNode<'a>) -> Option<&'a str> {
    node.facts
        .get(FACT_SOURCE_DIGEST)
        .or_else(|| node.facts.get(FACT_MEAN_SOURCE))
        .map(String::as_str)
}

fn covered(contract_coordinates: &str, sources: &[&UpstreamNode<'_>]) -> bool {
    let mut carried: Vec<&str> = Vec::new();
    for source in sources {
        if let Some(list) = source.facts.get(FACT_COORDINATES) {
            carried.extend(list.split(',').filter(|c| !c.is_empty()));
        }
    }
    contract_coordinates.split(',').filter(|c| !c.is_empty()).all(|c| carried.contains(&c))
}

fn check_relationship(
    inspected: &Inspected,
    upstream: &[UpstreamNode<'_>],
) -> Result<(), NodeFailure> {
    let Some((relationship, left, right)) = &inspected.relationship else {
        return Ok(());
    };
    let find = |id: &str| upstream.iter().find(|u| u.id == id);
    let (Some(a), Some(b)) = (find(left), find(right)) else {
        return Err(failure(
            BundleStage::GraphOrSnapshotMismatch,
            "a node the relationship names is not verified upstream of it",
        ));
    };
    if *relationship == EvidenceRelationship::Independent
        && let (Some(x), Some(y)) =
            (a.facts.get(FACT_EVIDENCE_DIGEST), b.facts.get(FACT_EVIDENCE_DIGEST))
        && x == y
    {
        return Err(failure(
            BundleStage::SwappedEvidence,
            "the nodes are declared independent but rest on the same evidence",
        ));
    }
    Ok(())
}

fn check_receipts(inspected: &Inspected, upstream: &[UpstreamNode<'_>]) -> Result<(), NodeFailure> {
    for receipt in &inspected.receipts {
        let prefix = format!("{}|{}|", receipt.provider_id, receipt.snapshot_id);
        for claim in upstream.iter().filter(|u| u.kind == NodeKind::ExternalClaim) {
            let Some(request) = claim
                .facts
                .get(FACT_PROVIDER_BINDING)
                .and_then(|binding| binding.strip_prefix(prefix.as_str()))
            else {
                continue;
            };
            if request != receipt.request {
                return Err(failure(
                    BundleStage::ProviderRequestChanged,
                    format!(
                        "the receipt answered request `{}` but upstream node `{}` answered `{request}`",
                        receipt.request, claim.id
                    ),
                ));
            }
            if receipt.verified
                && claim.facts.get(FACT_TRUST).map(String::as_str) != Some(TRUST_VERIFIED)
            {
                return Err(failure(
                    BundleStage::SwappedEvidence,
                    format!(
                        "the receipt claims verification that node `{}` does not retain",
                        claim.id
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Frozen scores must describe the same fit as every upstream execution receipt.
fn check_recalculation_binding(
    inspected: &Inspected,
    upstream: &[UpstreamNode<'_>],
) -> Result<(), NodeFailure> {
    if let Some(expected) = inspected.facts.get("recalc_score_identity") {
        for source in upstream {
            if let Some(actual) = source.facts.get("recalc_score_identity")
                && expected != actual
            {
                return Err(failure(
                    BundleStage::SwappedEvidence,
                    "frozen scores and execution receipt name different executed fits",
                ));
            }
        }
    }
    Ok(())
}

fn cross_check(
    inspected: &mut Inspected,
    upstream: &[UpstreamNode<'_>],
) -> Result<(), NodeFailure> {
    check_rollout_binding(inspected, upstream)?;
    check_recalculation_binding(inspected, upstream)?;
    check_relationship(inspected, upstream)?;
    check_receipts(inspected, upstream)?;
    let contracts: Vec<&UpstreamNode<'_>> =
        upstream.iter().filter(|u| u.kind == NodeKind::DecisionContract).collect();
    let matched_contract = match &inspected.contract {
        Some(identity) => {
            let found = contracts.iter().copied().find(|c| c.identity == identity.as_str());
            if found.is_none() && (inspected.contract_required || !contracts.is_empty()) {
                return Err(failure(
                    BundleStage::GraphOrSnapshotMismatch,
                    "the artifact is bound to a decision contract that is not upstream of it",
                ));
            }
            found
        }
        None => None,
    };
    let sources: Vec<&UpstreamNode<'_>> = upstream
        .iter()
        .filter(|u| {
            matches!(
                u.kind,
                NodeKind::Distribution
                    | NodeKind::CohortDecisionSource
                    | NodeKind::CounterfactualTransportResult
                    | NodeKind::LedgerPooledResult
                    | NodeKind::ExternalClaim
                    | NodeKind::ObservationQuery
                    | NodeKind::ScientificBridge
                    | NodeKind::ScientificBridgeImage
            )
        })
        .collect();
    let mut matched: Vec<&UpstreamNode<'_>> = Vec::new();
    if inspected.sources_must_be_upstream {
        for digest in &inspected.sources {
            let Some(found) =
                sources.iter().copied().find(|s| source_digest_of(s) == Some(digest.as_str()))
            else {
                return Err(failure(
                    BundleStage::TamperedQuantity,
                    "the artifact rests on draws or means that are not upstream of it",
                ));
            };
            matched.push(found);
        }
    } else {
        for source in sources.iter().copied().filter(|s| {
            matches!(
                s.kind,
                NodeKind::Distribution | NodeKind::ObservationQuery | NodeKind::ScientificBridge
            ) && s.facts.contains_key(FACT_SOURCE_DIGEST)
        }) {
            if let Some(digest) = source_digest_of(source) {
                if !inspected.sources.iter().any(|own| own == digest) {
                    return Err(failure(
                        BundleStage::TamperedQuantity,
                        format!(
                            "the artifact was not computed from the draws of upstream node `{}`",
                            source.id
                        ),
                    ));
                }
                matched.push(source);
            }
        }
    }
    if let (true, Some(contract)) = (inspected.bound_to_contract, matched_contract) {
        check_contract_sources(inspected, contract, &matched)?;
    }
    Ok(())
}

fn check_contract_sources(
    inspected: &mut Inspected,
    contract: &UpstreamNode<'_>,
    matched: &[&UpstreamNode<'_>],
) -> Result<(), NodeFailure> {
    for key in [FACT_REQUIRES_LAW, FACT_REQUIRES_DISTRIBUTION] {
        if let Some(value) = contract.facts.get(key) {
            publish(&mut inspected.facts, key, value.clone());
        }
    }
    if let Some(own) = contract.facts.get(FACT_COORDINATES)
        && !matched.is_empty()
        && !covered(own, matched)
    {
        return Err(failure(
            BundleStage::TamperedQuantity,
            "an action reads a coordinate its sources do not carry",
        ));
    }
    if contract.facts.contains_key(FACT_REQUIRES_DISTRIBUTION)
        && let Some(mean_only) = matched
            .iter()
            .find(|s| s.facts.get(FACT_LAW).map(String::as_str) == Some(LAW_MEAN_ONLY))
    {
        return Err(failure(
            BundleStage::UnsupportedLaw,
            format!(
                "the decision needs a distribution but upstream node `{}` supplies a mean only",
                mean_only.id
            ),
        ));
    }
    if let Some(transport) =
        matched.iter().find(|node| node.kind == NodeKind::CounterfactualTransportResult)
    {
        artifact_inspection::replay_counterfactual_decision(inspected, contract, transport)?;
    }
    Ok(())
}

fn check_rollout_binding(
    inspected: &Inspected,
    upstream: &[UpstreamNode<'_>],
) -> Result<(), NodeFailure> {
    if let Some(identity) = inspected.facts.get("rollout_source_identity")
        && !upstream
            .iter()
            .any(|node| node.kind == NodeKind::Distribution && node.identity == identity)
    {
        return Err(failure(
            BundleStage::SwappedEvidence,
            "rollout requires its original full source law upstream",
        ));
    }
    for rollout in upstream.iter().filter(|node| node.kind == NodeKind::Rollout) {
        let expected = rollout.facts.get("rollout_terminal_decision");
        if expected != inspected.facts.get("rollout_terminal_decision")
            || rollout.facts.get("rollout_ranking_identity").map(String::as_str)
                != Some(inspected.identity.as_str())
        {
            return Err(failure(
                BundleStage::TamperedQuantity,
                "study ranking differs from rollout terminal decision or original ranking identity",
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Public surface
// ---------------------------------------------------------------------------

/// What a bundle builder reads from an artifact's bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct ArtifactDescription {
    /// The node kind the artifact fills.
    pub kind: NodeKind,
    /// The identity the artifact's own consumer recomputed.
    pub identity: String,
    /// The facts the artifact publishes.
    pub facts: BTreeMap<String, String>,
    /// Named numbers read from the decoded artifact.
    pub values: Vec<(String, f64)>,
}

/// Decode an artifact on its own through its own consumer and report its
/// identity and published facts, without any upstream node. A decision result is
/// checked against the contract and source digests it states; the bundle
/// verifier then requires those to be the nodes upstream of it.
///
/// # Errors
/// An artifact its own consumer refuses, or a kind without a verifier.
pub fn describe_artifact(kind: NodeKind, bytes: &[u8]) -> Result<ArtifactDescription, NodeFailure> {
    let inspected = inspect(kind, bytes)?;
    Ok(ArtifactDescription {
        kind,
        identity: inspected.identity,
        facts: inspected.facts,
        values: inspected.values,
    })
}

/// The node kind of an artifact that is a bare CBOR record and not a container: an
/// observation query or a propagation chain, each recognised by decoding it as that
/// record (a record of another format refuses before its payload is interpreted).
fn detect_record(bytes: &[u8]) -> Option<NodeKind> {
    if bytes.len() > MAX_SNIFF_BYTES {
        return None;
    }
    if ObservationQueryArtifactWire::decode(bytes).is_ok() {
        return Some(NodeKind::ObservationQuery);
    }
    if PropagationChainRecordWire::decode(bytes).is_ok() {
        return Some(NodeKind::PropagationChain);
    }
    None
}

/// The node kind a container's artifact fills, read from its manifest kind label.
#[must_use]
pub fn detect_node_kind(bytes: &[u8]) -> Option<NodeKind> {
    if LedgerPoolSelection::recognizes(bytes) {
        return Some(NodeKind::LedgerPooledResult);
    }
    if PagIdentificationArtifact::recognizes(bytes) {
        return Some(NodeKind::PagIdentification);
    }
    if antecedent_io_core::compiled_study::family_artifact_kind(bytes).as_deref()
        == Some(crate::source_projection_artifact::FAMILY_KIND)
    {
        return SourceProjectionArtifact::inspect(bytes).ok().map(|artifact| artifact.node_kind());
    }
    // A relationship is a short text record, not a sectioned container.
    if bytes.starts_with(RELATIONSHIP_MAGIC.as_bytes()) {
        return Some(NodeKind::EvidenceRelationship);
    }
    let Ok(label) = container_label(bytes, MAX_SNIFF_BYTES) else {
        return detect_record(bytes);
    };
    match label.as_str() {
        "analysis_result" => {
            let (_, _, body) = antecedent_io_core::decode_analysis_result_artifact(bytes).ok()?;
            if incidence_source_inspection::is_delayed_entry_band(&body) {
                Some(NodeKind::DelayedEntrySurvivalBandResult)
            } else {
                incidence_source_inspection::is_delayed_entry_incidence(&body)
                    .then_some(NodeKind::DelayedEntryIncidenceResult)
                    .or_else(|| {
                        let interval = body.longitudinal_regime.as_ref().is_some_and(|fit| {
                            fit.value_interval_95.is_some() || fit.schedule_family.is_some()
                        });
                        (interval && matches!(&body.query, antecedent_io_core::CausalQueryWire::LongitudinalRegime(query)
                            if query.periods == 4 && query.method == "sequential_dr"
                                || query.periods == 2 && matches!(query.method.as_str(), "fitted_g_formula" | "compare_schedules" | "learn_schedule")))
                        .then_some(NodeKind::LongitudinalRegimeResult)
                    })
            }
        }
        crate::intervention_schedule_decision::artifact::EVIDENCE_KIND => {
            Some(NodeKind::IntegratedScheduleEvidence)
        }
        crate::intervention_schedule_decision::artifact::DECISION_KIND => {
            Some(NodeKind::IntegratedScheduleDecision)
        }
        // A per-family export is a saved-study container around the family record.
        antecedent_io_core::compiled_study::KIND => detect_record(bytes),
        KIND_SCIENTIFIC_BRIDGE => Some(NodeKind::ScientificBridge),
        antecedent_io_core::patient_surrogate::PATIENT_SURROGATE_ARTIFACT_KIND => {
            Some(NodeKind::PatientSurrogateIdentification)
        }
        KIND_DISTRIBUTION => Some(NodeKind::Distribution),
        COHORT_DECISION_ARTIFACT_KIND => Some(NodeKind::CohortDecisionSource),
        antecedent_io_core::compact_export::COMPACT_EXPORT_ARTIFACT_KIND => {
            Some(NodeKind::CompactFittedEffectModel)
        }
        antecedent_io_core::bridge_image_artifact::BRIDGE_IMAGE_ARTIFACT => {
            Some(NodeKind::ScientificBridgeImage)
        }
        KIND_EXTERNAL_CLAIM => Some(NodeKind::ExternalClaim),
        EVIDENCE_LEDGER_ARTIFACT_FEATURE => Some(NodeKind::EvidenceLedger),
        KIND_CONTRACT | KIND_ADMISSIBLE => Some(NodeKind::DecisionContract),
        KIND_RESULT | KIND_ROBUST | KIND_STRUCTURAL => Some(NodeKind::DecisionResult),
        KIND_SENSITIVITY => Some(NodeKind::Sensitivity),
        DESIGN_RANKING_ARTIFACT_KIND => Some(NodeKind::StudyRanking),
        crate::rollout_artifact::ROLLOUT_KIND => Some(NodeKind::Rollout),
        INVERSE_QUERY_ARTIFACT_FEATURE => Some(NodeKind::InverseQuery),
        REPAIR_ARTIFACT_KIND => Some(NodeKind::RepairReport),
        antecedent_io_core::recalc_receipt_artifact::RECALC_RECEIPT_ARTIFACT_FEATURE => {
            Some(NodeKind::RecalculationReceipt)
        }
        antecedent_io_core::frozen_scores_artifact::FROZEN_SCORES_ARTIFACT_FEATURE => {
            Some(NodeKind::FrozenScores)
        }
        _ => None,
    }
}

fn verify_kind(
    kind: NodeKind,
    bytes: &[u8],
    upstream: &[UpstreamNode<'_>],
) -> Result<VerifiedNode, NodeFailure> {
    let mut inspected = inspect(kind, bytes)?;
    cross_check(&mut inspected, upstream)?;
    Ok(VerifiedNode {
        identity: inspected.identity,
        facts: inspected.facts,
        values: inspected.values,
    })
}

macro_rules! kind_verifier {
    ($(#[$doc:meta])* $name:ident, $kind:expr) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name;

        impl NodeVerifier for $name {
            fn kind(&self) -> NodeKind {
                $kind
            }

            fn verify(
                &self,
                _node_id: &str,
                bytes: &[u8],
                upstream: &[UpstreamNode<'_>],
            ) -> Result<VerifiedNode, NodeFailure> {
                verify_kind($kind, bytes, upstream)
            }
        }
    };
}

kind_verifier!(
    /// Verifies a `joint_distribution_v1` artifact and publishes its law
    /// (`joint_draw` only for aligned joint draws), coordinates, snapshot and trust.
    DistributionVerifier,
    NodeKind::Distribution
);
kind_verifier!(
    /// Verifies an `external_response_claim_v1` artifact: `mean_only`, trust
    /// `externally_attested` unless the verification receipt is retained, its exact
    /// request, evidence digest and snapshot.
    ExternalClaimVerifier,
    NodeKind::ExternalClaim
);
kind_verifier!(
    /// Verifies a decision contract or an admissible decision contract and
    /// publishes the coordinates its actions read and what its functional needs of a
    /// source.
    DecisionContractVerifier,
    NodeKind::DecisionContract
);
kind_verifier!(
    /// Verifies a decision, robust decision or structural decision result against
    /// the contract and the sources upstream of it.
    DecisionResultVerifier,
    NodeKind::DecisionResult
);
kind_verifier!(
    /// Verifies a `sensitivity_decision_v1` artifact by recomputation.
    SensitivityVerifier,
    NodeKind::Sensitivity
);
kind_verifier!(
    /// Verifies a `design_ranking_v1` artifact by replaying every candidate.
    StudyRankingVerifier,
    NodeKind::StudyRanking
);
kind_verifier!(
    /// Verifies source-state projection, terminal actions and study ranking together.
    RolloutVerifier,
    NodeKind::Rollout
);
kind_verifier!(
    /// Verifies an inverse functional query by re-evaluating it.
    InverseQueryVerifier,
    NodeKind::InverseQuery
);
kind_verifier!(
    /// Verifies a repair search receipt by replaying the whole search.
    RepairReportVerifier,
    NodeKind::RepairReport
);
kind_verifier!(
    /// Verifies an evidence-relationship record against the nodes it names.
    EvidenceRelationshipVerifier,
    NodeKind::EvidenceRelationship
);

kind_verifier!(
    /// Verifies an observation query by computing its result again; a redraw query
    /// publishes its aligned draws as a source.
    ObservationQueryVerifier,
    NodeKind::ObservationQuery
);
kind_verifier!(
    /// Verifies a scientific bridge by deriving it again; a bridge of draws
    /// publishes the bridged aligned table as a source.
    ScientificBridgeVerifier,
    NodeKind::ScientificBridge
);
kind_verifier!(
    /// Verifies a propagation chain by running every stage again.
    PropagationChainVerifier,
    NodeKind::PropagationChain
);

kind_verifier!(
    /// Verifies a historical selective receipt without supplying executable state.
    RecalculationReceiptVerifier,
    NodeKind::RecalculationReceipt
);
kind_verifier!(
    /// Verifies frozen same-row scores and their producing snapshot/fit bindings.
    FrozenScoresVerifier,
    NodeKind::FrozenScores
);

kind_verifier!(
    /// Verifies the source-bearing target-cause cumulative incidence interval.
    DelayedEntryIncidenceResultVerifier,
    NodeKind::DelayedEntryIncidenceResult
);

kind_verifier!(
    /// Verifies a compact model's retained prediction basis and evidence.
    CompactFittedEffectModelVerifier,
    NodeKind::CompactFittedEffectModel
);

kind_verifier!(
    /// Verifies the source-bearing delayed-entry curve difference band.
    DelayedEntrySurvivalBandResultVerifier,
    NodeKind::DelayedEntrySurvivalBandResult
);

kind_verifier!(
    /// Verifies a source-bearing four-decision sequential DR regime interval.
    LongitudinalRegimeResultVerifier,
    NodeKind::LongitudinalRegimeResult
);

kind_verifier!(
    /// Replays a direct PAG conclusion from its invariant orientation premises and query.
    PagIdentificationVerifier,
    NodeKind::PagIdentification
);

/// The verifier of one node kind, when it has one.
#[must_use]
pub fn verifier_for(kind: NodeKind) -> Option<Box<dyn NodeVerifier>> {
    let verifier: Box<dyn NodeVerifier> = match kind {
        NodeKind::CausalContract
        | NodeKind::Attestation
        | NodeKind::QuantityCoordinates
        | NodeKind::Transformation => Box::new(SourceProjectionVerifier(kind)),
        NodeKind::Distribution => Box::new(DistributionVerifier),
        NodeKind::CompactFittedEffectModel => Box::new(CompactFittedEffectModelVerifier),
        NodeKind::DelayedEntryIncidenceResult => Box::new(DelayedEntryIncidenceResultVerifier),
        NodeKind::DelayedEntrySurvivalBandResult => {
            Box::new(DelayedEntrySurvivalBandResultVerifier)
        }
        NodeKind::CohortDecisionSource => {
            Box::new(CohortDecisionSourceVerifier::new(&ExecutionContext::production_default(0)))
        }
        NodeKind::EvidenceLedger => {
            Box::new(EvidenceLedgerVerifier::new(&ExecutionContext::production_default(0)))
        }
        NodeKind::LedgerPooledResult => Box::new(LedgerPooledResultVerifier),
        NodeKind::LongitudinalRegimeResult => Box::new(LongitudinalRegimeResultVerifier),
        NodeKind::PagIdentification => Box::new(PagIdentificationVerifier),
        NodeKind::IntegratedScheduleEvidence => {
            Box::new(crate::intervention_schedule_decision::artifact::EvidenceVerifier::UNTRUSTED)
        }
        NodeKind::IntegratedScheduleDecision => {
            Box::new(crate::intervention_schedule_decision::artifact::DecisionVerifier::untrusted(
                ExecutionContext::production_default(0),
            ))
        }
        NodeKind::ExternalClaim => Box::new(ExternalClaimVerifier),
        NodeKind::DecisionContract => Box::new(DecisionContractVerifier),
        NodeKind::DecisionResult => Box::new(DecisionResultVerifier),
        NodeKind::Sensitivity => Box::new(SensitivityVerifier),
        NodeKind::StudyRanking => Box::new(StudyRankingVerifier),
        NodeKind::Rollout => Box::new(RolloutVerifier),
        NodeKind::InverseQuery => Box::new(InverseQueryVerifier),
        NodeKind::RepairReport => Box::new(RepairReportVerifier),
        NodeKind::EvidenceRelationship => Box::new(EvidenceRelationshipVerifier),
        NodeKind::RecalculationReceipt => Box::new(RecalculationReceiptVerifier),
        NodeKind::FrozenScores => Box::new(FrozenScoresVerifier),
        NodeKind::ObservationQuery => Box::new(ObservationQueryVerifier),
        NodeKind::ScientificBridge => Box::new(ScientificBridgeVerifier),
        NodeKind::PropagationChain => Box::new(PropagationChainVerifier),
        _ => return None,
    };
    Some(verifier)
}

/// A consumer with a verifier registered for every kind in [`VERIFIABLE_KINDS`].
/// Native source projections retain their original unresolved operation until
/// a facade consumer supplies an opaque actual-execution resolution receipt.
#[must_use]
pub fn standard_consumer() -> BundleConsumer {
    register_standard_verifiers(BundleConsumer::new())
}

/// Register original consumers without replacing a host's existing source resolver.
#[doc(hidden)]
#[must_use]
pub fn register_standard_verifiers(consumer: BundleConsumer) -> BundleConsumer {
    VERIFIABLE_KINDS.into_iter().filter_map(verifier_for).fold(consumer, BundleConsumer::register)
}

#[cfg(test)]
mod identity_site_tests {
    use super::*;

    fn wire(regime: &str) -> ScientificQuantityWire {
        ScientificQuantityWire {
            version: 1,
            variable_id: "y".into(),
            variable_name: "y".into(),
            role: "outcome".into(),
            units: "USD".into(),
            population_id: "p".into(),
            regime_id: regime.into(),
            horizon: 0,
            functional_id: "mean".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }

    /// Coordinates are a set: every order and a repeat give one id list; dropping or changing
    /// a quantity changes it. Each id is a full framed BLAKE3 digest.
    #[test]
    fn site_coordinate_ids_are_a_set() {
        let all = [wire("a"), wire("b"), wire("c")];
        let base = coordinate_ids(all.iter());
        assert_eq!(base.len(), 3);
        assert!(base.iter().all(|id| id.len() == 64));
        for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            assert_eq!(coordinate_ids(order.iter().map(|&i| &all[i])), base);
        }
        assert_eq!(coordinate_ids(all.iter().chain(std::iter::once(&all[0]))), base);
        assert_ne!(coordinate_ids(all[1..].iter()), base);
        let mut changed = all.clone();
        changed[0].units = "EUR".into();
        assert_ne!(coordinate_ids(changed.iter()), base);
        // Text fields are length-framed: moving a character across a field boundary changes
        // the id.
        let mut shifted = wire("a");
        shifted.variable_id = "yy".into();
        shifted.variable_name = String::new();
        let mut original = wire("a");
        original.variable_id = "y".into();
        original.variable_name = "y".into();
        assert_ne!(coordinate_id(&shifted), coordinate_id(&original));
        let mut first = wire("a");
        first.conditioning = vec![
            antecedent_io_core::quantity_wire::QuantityConditionWire {
                variable_id: "a".into(),
                value_id: "1".into(),
            },
            antecedent_io_core::quantity_wire::QuantityConditionWire {
                variable_id: "b".into(),
                value_id: "2".into(),
            },
        ];
        let mut second = first.clone();
        second.conditioning.reverse();
        second.conditioning.push(second.conditioning[0].clone());
        assert_eq!(coordinate_id(&first), coordinate_id(&second));
    }
}

#[cfg(test)]
mod identity_collection_review {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn site_coordinate_digest_set_membership_through_publisher() {
        let quantity = |id: &str| ScientificQuantityWire {
            version: 1,
            variable_id: id.into(),
            variable_name: id.into(),
            role: "outcome".into(),
            units: "unit".into(),
            population_id: "pop".into(),
            regime_id: "obs".into(),
            horizon: 0,
            functional_id: "mean".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        };
        let source = [quantity("a"), quantity("b"), quantity("c")];
        let mut identities = BTreeMap::new();
        for mask in 0..8 {
            for reverse in [false, true] {
                let mut selected: Vec<_> =
                    (0..3).filter(|i| mask & (1 << i) != 0).map(|i| source[i].clone()).collect();
                if reverse {
                    selected.reverse();
                    if let Some(first) = selected.first().cloned() {
                        selected.push(first);
                    }
                }
                let ids = coordinate_ids(&selected);
                let mut facts = BTreeMap::new();
                publish_coordinates(&mut facts, &ids, true);
                let digest = facts[FACT_QUANTITY_DIGEST].clone();
                if let Some(old) = identities.insert(digest, mask) {
                    assert_eq!(old, mask);
                }
            }
        }
        assert_eq!(identities.len(), 8);
    }
    #[test]
    fn site_container_content_section_order_and_associations() {
        let header = antecedent_io_core::ArtifactContainer {
            kind: "review",
            note: "",
            max_bytes: None,
            artifact_id: "id",
            library_version: env!("CARGO_PKG_VERSION"),
        };
        let mut ids = std::collections::BTreeSet::new();
        for order in 0..2 {
            for values in 0..2 {
                let mut sections = [
                    ("a", if values == 0 { b"x" } else { b"y" }),
                    ("b", if values == 0 { b"y" } else { b"x" }),
                ];
                if order == 1 {
                    sections.reverse();
                }
                let sections: Vec<_> = sections
                    .iter()
                    .map(|(id, bytes)| antecedent_io_core::OutSection {
                        id,
                        content_type: "application/octet-stream",
                        bytes: *bytes,
                    })
                    .collect();
                let bytes = antecedent_io_core::encode_container(&header, &sections).unwrap();
                assert!(ids.insert(content_identity("tag", &bytes, bytes.len()).unwrap()));
            }
        }
        assert_eq!(ids.len(), 4);
        let repeated = [
            antecedent_io_core::OutSection {
                id: "a",
                content_type: "application/octet-stream",
                bytes: b"x",
            },
            antecedent_io_core::OutSection {
                id: "a",
                content_type: "application/octet-stream",
                bytes: b"y",
            },
        ];
        match antecedent_io_core::encode_container(&header, &repeated) {
            Err(_) => (),
            Ok(bytes) => assert!(open(&bytes, bytes.len()).is_err()),
        }
    }
}
