//! Contract seal, claim acceptance and host projection.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::dr_replay::{HeldSource, SourceReplayBounds, hold_source_section};
use super::verify::{
    contract_unresolved_split, contract_unresolved_with_source, producer_encoding_unresolved,
    verify_stored_payloads,
};

use std::sync::Arc;

use antecedent_contract::{
    AcceptanceReport, ClaimDomains, ClaimKind, ConsumerProfile, DomainStatus, HandoffReceipt,
    IDENTIFICATION_NOT_CLAIMED,
};
use antecedent_core::SemanticDigest;
use antecedent_core::identification::IdentificationStatus;
use serde::{Deserialize, Serialize};

use super::{
    AnalysisResultConsumption, AnalysisResultContractWire, CONTRACT_SECTION,
    CONTRACT_SECTION_FORMAT, ClaimSectionWire, ContractIdentitiesWire,
};
use crate::contract_reason::{ContractReason, publish_reasons};
use crate::contract_wire::{
    IdentificationSlotWire, ReasoningSectionWire, SlotSectionWire, SupportSlotWire,
};
use crate::identity::{ClaimIdentityWire, IdentificationProductWire, claim_digest, payload_digest};
use crate::{
    AnalysisResultHeader, AnalysisResultWire, EncodedArtifact, IoError, RefutationReportWire,
    StructuralWeightBasisWire, to_cbor,
};

/// Acceptance and handoff operation stored as the historical `snake_case` text.
///
/// [`AcceptanceReport`] keeps `Arc<str>` because that type lives in
/// `antecedent-contract`. These variants are the only texts this crate writes.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AcceptanceOp {
    /// Store the artifact bytes.
    Store,
    /// Forward the artifact bytes.
    Forward,
    /// Read the result body.
    ReadBody,
    /// Verify the contract section.
    VerifyContract,
    /// Inspect the bound claim.
    InspectClaim,
    /// Retain the artifact bytes on a restricted handoff.
    Bytes,
    /// Operation dropped when a claim is not accepted.
    AcceptAsClaim,
}

impl AcceptanceOp {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Store => "store",
            Self::Forward => "forward",
            Self::ReadBody => "read_body",
            Self::VerifyContract => "verify_contract",
            Self::InspectClaim => "inspect_claim",
            Self::Bytes => "bytes",
            Self::AcceptAsClaim => "accept_as_claim",
        }
    }

    fn label(self) -> Arc<str> {
        Arc::from(self.as_str())
    }
}

#[derive(Serialize)]
pub(in crate::contract_section) struct SealWire<'a> {
    format: u16,
    identities: &'a ContractIdentitiesWire,
    reasoning: &'a ReasoningSectionWire,
    graph_class: &'a str,
    structure_source: &'a str,
    identifier: Option<&'a str>,
    estimator: Option<&'a str>,
}

/// Seal binding every advertised identity, the four reasoning slots, and the
/// section's audit fields.
///
/// Recomputed on consume. A claim id covers the seal, so no reported slot,
/// domain, graph class, identifier, or estimator is outside a digest.
///
/// # Errors
///
/// CBOR encode failure.
pub fn contract_seal(
    identities: &ContractIdentitiesWire,
    reasoning: &ReasoningSectionWire,
    graph_class: &str,
    structure_source: &str,
    identifier: Option<&str>,
    estimator: Option<&str>,
) -> Result<[u8; 32], IoError> {
    let bytes = to_cbor(&SealWire {
        format: CONTRACT_SECTION_FORMAT,
        identities,
        reasoning,
        graph_class,
        structure_source,
        identifier,
        estimator,
    })?;
    Ok(payload_digest("analysis_result.contract.seal", &bytes))
}

pub(in crate::contract_section) fn contract_seal_of(
    contract: &AnalysisResultContractWire,
) -> Result<[u8; 32], IoError> {
    contract_seal(
        &contract.identities,
        &contract.reasoning,
        &contract.graph_class,
        &contract.structure_source,
        contract.identifier.as_deref(),
        contract.estimator.as_deref(),
    )
}

/// Digest of an executed result body, bound into the claim id.
///
/// Covers every body field: scalar, standard error, assumptions, diagnostics,
/// refutations, response, posterior draws, mediation grid, structural atoms,
/// and the identification certificate. The native execution observation is a
/// record of how one run did its work (a fit, or a reuse of a frozen fit), not
/// part of what the result claims, so the claim identity leaves it out: a
/// retained study that re-estimates reproduces its own claim.
///
/// # Errors
///
/// CBOR encode failure.
pub fn result_digest(body: &AnalysisResultWire) -> Result<[u8; 32], IoError> {
    if body.native_execution.is_none() {
        return crate::identity::payload_digest_of("analysis_result.body", body);
    }
    let mut claimed = body.clone();
    claimed.native_execution = None;
    crate::identity::payload_digest_of("analysis_result.body", &claimed)
}

/// Claim kind implied by a result body and its identification slot.
///
/// The single rule shared by the producer and the independent consumer.
#[must_use]
pub fn claim_kind(
    body: &AnalysisResultWire,
    identification: Option<&IdentificationSlotWire>,
) -> ClaimKind {
    if body.policy_value.is_some() {
        return ClaimKind::PolicyValue;
    }
    if body.response.is_some() {
        return ClaimKind::Response;
    }
    // A description of the observed law is associational whatever its identification slot
    // says: no slot turns an association section into a causal claim.
    if body.association.is_some() {
        return ClaimKind::Associational;
    }
    // An identified set is never a point, whatever status the identification slot carries.
    if body.iv_bounds.is_some() {
        return ClaimKind::Bounds;
    }
    // A claim that states no identification slot (and does not say identification is not
    // claimed) has established nothing about identification: it is incomplete, never a point.
    // No producer seals a claim without the slot (an executed result always carries one, an
    // association states `not_claimed`), so no sealed claim changes kind under this rule.
    let Some(slot) = identification else {
        return ClaimKind::Incomplete;
    };
    let kind =
        slot_claim_kind(validated_status(slot), slot.identified_mass, slot.weight_basis.is_some());
    if kind == ClaimKind::Mixture
        && body.structural_response.as_ref().is_some_and(|mixture| mixture.identified_set.is_some())
    {
        return ClaimKind::Bounds;
    }
    kind
}

// The wire can bypass the typed constructor. Validate the same partition before
// deriving either the shape or the identification domain. The basis is read
// separately and does not participate in mass validation.
fn validated_status(slot: &IdentificationSlotWire) -> Option<IdentificationStatus> {
    let status = IdentificationStatus::from_name(&slot.status)?;
    antecedent_contract::IdentificationSlot::try_new(
        status,
        slot.identified_mass,
        slot.unidentified_mass,
        slot.unevaluable_mass,
        slot.incomplete_search_mass,
        slot.full_mass_scope,
        None,
        slot.search_capped,
    )
    .ok()
    .map(|valid| valid.status)
}

/// The claim kind an identification slot alone supports: the one rule behind [`claim_kind`]
/// and every compiled route's claim demand.
///
/// A partially identified status is bounds; a status that identifies a value (nonparametric,
/// parametric or prior restrictions, or a graph-dependent class whose every member identifies
/// it) is a point only with all of the mass identified and no structural weights, and a
/// mixture otherwise; a status that is not identified, or that this reader does not know
/// (`None`), is incomplete. The kind is the shape of the value; whether identification is
/// established is the identification domain ([`status_identifies_a_point`]).
#[must_use]
pub fn slot_claim_kind(
    status: Option<IdentificationStatus>,
    identified_mass: f64,
    weighted: bool,
) -> ClaimKind {
    if !(0.0..=1.0).contains(&identified_mass) {
        return ClaimKind::Incomplete;
    }
    match status {
        Some(IdentificationStatus::PartiallyIdentified) => ClaimKind::Bounds,
        Some(
            IdentificationStatus::NonparametricallyIdentified
            | IdentificationStatus::IdentifiedUnderParametricRestrictions
            | IdentificationStatus::IdentifiedUnderPriorRestrictions
            | IdentificationStatus::GraphDependent,
        ) => {
            // Any mass short of full identification, or a weighted mixture, is not a point.
            if identified_mass < 1.0 || weighted { ClaimKind::Mixture } else { ClaimKind::Point }
        }
        Some(IdentificationStatus::NotIdentified) | None => ClaimKind::Incomplete,
    }
}

/// The one rule for "point identified" that every restatement of it reads: a nonparametric
/// or parametric status. Prior restrictions identify under a prior, a graph-dependent status
/// depends on the structure and a partial status identifies a set, so none of them
/// establishes the identification domain ([`claim_domain_statuses`]).
#[must_use]
pub const fn status_identifies_a_point(status: IdentificationStatus) -> bool {
    matches!(
        status,
        IdentificationStatus::NonparametricallyIdentified
            | IdentificationStatus::IdentifiedUnderParametricRestrictions
    )
}

/// [`status_identifies_a_point`] over a wire spelling; an unknown spelling identifies nothing.
#[must_use]
pub fn status_name_identifies_a_point(status: &str) -> bool {
    IdentificationStatus::from_name(status).is_some_and(status_identifies_a_point)
}

/// Wire spelling of [`claim_kind`].
#[must_use]
pub fn claim_kind_name(
    body: &AnalysisResultWire,
    identification: Option<&IdentificationSlotWire>,
) -> &'static str {
    claim_kind(body, identification).as_str()
}

/// Whether an identification section states that identification is not claimed.
///
/// A noncausal claim has nothing to identify, so its identification slot is
/// unavailable for the stable reason [`IDENTIFICATION_NOT_CLAIMED`]. Any other
/// unavailable reason, or a present slot, is an ordinary causal claim.
#[must_use]
pub fn identification_not_claimed(section: &SlotSectionWire<IdentificationSlotWire>) -> bool {
    section.value.is_none() && section.unavailable.as_deref() == Some(IDENTIFICATION_NOT_CLAIMED)
}

/// [`claim_kind`] over the whole identification section.
///
/// A section that states identification is not claimed implies an
/// `associational` claim whatever the body carries; every other section reads
/// as [`claim_kind`] does. The producer and the independent consumer both
/// call this one rule.
#[must_use]
pub fn claim_kind_of_section(
    body: &AnalysisResultWire,
    identification: &SlotSectionWire<IdentificationSlotWire>,
) -> ClaimKind {
    if identification_not_claimed(identification) {
        return ClaimKind::Associational;
    }
    claim_kind(body, identification.value.as_ref())
}

/// Wire spelling of [`claim_kind_of_section`].
#[must_use]
pub fn claim_kind_name_of_section(
    body: &AnalysisResultWire,
    identification: &SlotSectionWire<IdentificationSlotWire>,
) -> &'static str {
    claim_kind_of_section(body, identification).as_str()
}

/// Refuter ids whose outcome speaks to empirical support (overlap / positivity).
pub(in crate::contract_section) fn is_support_refuter(refuter: &str) -> bool {
    refuter.starts_with("overlap.") || refuter == "positivity"
}

/// Diagnostic code an estimate records when its overlap policy binds (see
/// [`support_empirical`]).
pub const OVERLAP_LIMITED_DIAGNOSTIC: &str = "estimate.overlap.limited";

/// Diagnostic code an estimate records when its resampling interval dropped replicates.
pub const BOOTSTRAP_LIMITED_DIAGNOSTIC: &str = "estimate.bootstrap.limited";

/// Diagnostic code a result records when its returned posterior has weak sampler diagnostics.
pub const MCMC_LIMITED_DIAGNOSTIC: &str = "estimate.mcmc.limited";

/// Suffix that marks a body diagnostic as limiting empirical support.
const LIMITED_DIAGNOSTIC_SUFFIX: &str = ".limited";

/// Area a `.limited` diagnostic code names: the code without the `.limited` suffix and without
/// a leading `estimate.` (`estimate.overlap.limited` is `overlap`, `cyclic.limited` is
/// `cyclic`). `None` for a code that does not end in `.limited`.
fn limited_area(code: &str) -> Option<&str> {
    let area = code.strip_suffix(LIMITED_DIAGNOSTIC_SUFFIX)?;
    let area = area.strip_prefix("estimate.").unwrap_or(area);
    (!area.is_empty()).then_some(area)
}

/// Empirical support label from executed refutations and the estimate's diagnostics.
///
/// Precedence: `failed:<refuter>` naming the first failed overlap / positivity check; then
/// `limited:<area>` for the first body diagnostic whose code ends in `.limited` (the code
/// without `.limited` and a leading `estimate.`, so `estimate.overlap.limited` gives
/// `limited:overlap`); then `limited:refuter.<id>` for the first failed non-support refuter
/// (evidence against the assumptions, not a contradiction of support); then `supported` when
/// every support check passed; `None` when no support check ran and nothing limits support.
#[must_use]
pub fn support_empirical(
    refutations: &[RefutationReportWire],
    diagnostics: &[crate::DiagnosticWire],
) -> Option<String> {
    // A mixed legacy/scoped collection cannot establish a whole-result verdict.
    let has_scoped = refutations.iter().any(|report| report.scope.is_some());
    if has_scoped {
        // Unscoped diagnostics cannot be safely attributed to the whole target
        // when scoped checks are present; retain them without a whole verdict.
        return None;
    }
    let mut checks = refutations
        .iter()
        .filter(|report| !has_scoped && is_support_refuter(&report.refuter))
        .peekable();
    if let Some(failed) = checks.clone().find(|report| !report.passed) {
        return Some(format!("failed:{}", failed.refuter));
    }
    if let Some(area) = diagnostics.iter().find_map(|diagnostic| limited_area(&diagnostic.code)) {
        return Some(format!("limited:{area}"));
    }
    if let Some(failed) = refutations
        .iter()
        .find(|report| !has_scoped && !is_support_refuter(&report.refuter) && !report.passed)
    {
        return Some(format!("limited:refuter.{}", failed.refuter));
    }
    checks.peek().map(|_| "supported".into())
}

/// Identification / support / evaluated domain statuses of a claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimDomainsWire {
    /// Identification domain status.
    pub identification: String,
    /// Support domain status.
    pub support: String,
    /// Evaluated domain status.
    pub evaluated: String,
}

/// Claim domains implied by the reasoning slots.
///
/// Identified (and evaluated) only for a full-mass, nonparametric or
/// parametric identification. Supported only when the matrix cell is
/// supported and every executed support check passed; a failed check is
/// `contradicted`; a refused or not-applicable cell is `outside_scope`.
#[must_use]
pub fn claim_domains(
    support: Option<&SupportSlotWire>,
    identification: Option<&IdentificationSlotWire>,
) -> ClaimDomainsWire {
    let domains = claim_domain_statuses(support, identification);
    ClaimDomainsWire {
        identification: domains.identification.as_str().into(),
        support: domains.support.as_str().into(),
        evaluated: domains.evaluated.as_str().into(),
    }
}

/// [`claim_domains`] as typed statuses.
#[must_use]
pub fn claim_domain_statuses(
    support: Option<&SupportSlotWire>,
    identification: Option<&IdentificationSlotWire>,
) -> ClaimDomains {
    let identified = identification.is_some_and(|slot| {
        validated_status(slot).is_some_and(status_identifies_a_point)
            && slot.unidentified_mass == 0.0
            && slot.unevaluable_mass == 0.0
            && slot.incomplete_search_mass == 0.0
    });
    let support_domain = match support {
        Some(slot) if matches!(slot.matrix_status.as_str(), "not_supported" | "not_applicable") => {
            DomainStatus::OutsideScope
        }
        Some(slot) if slot.empirical.starts_with("failed:") => DomainStatus::Contradicted,
        Some(slot) if slot.empirical.starts_with("limited:") => DomainStatus::Limited,
        Some(slot) if slot.matrix_status == "supported" && slot.empirical == "supported" => {
            DomainStatus::Supported
        }
        _ => DomainStatus::Unknown,
    };
    ClaimDomains::new(
        if identified { DomainStatus::Identified } else { DomainStatus::Unknown },
        support_domain,
        if identified { DomainStatus::Evaluated } else { DomainStatus::Unknown },
    )
}

/// [`claim_domains`] over the whole identification section.
///
/// A noncausal claim reports identification as `not_claimed`, never as a
/// failed or unknown identification, and is evaluated: the association it
/// states was computed from the data the result carries. Its support domain is
/// read exactly as a causal claim's.
#[must_use]
pub fn claim_domains_of_section(
    support: Option<&SupportSlotWire>,
    identification: &SlotSectionWire<IdentificationSlotWire>,
) -> ClaimDomainsWire {
    let domains = claim_domain_statuses_of_section(support, identification);
    ClaimDomainsWire {
        identification: domains.identification.as_str().into(),
        support: domains.support.as_str().into(),
        evaluated: domains.evaluated.as_str().into(),
    }
}

/// [`claim_domains_of_section`] as typed statuses.
#[must_use]
pub fn claim_domain_statuses_of_section(
    support: Option<&SupportSlotWire>,
    identification: &SlotSectionWire<IdentificationSlotWire>,
) -> ClaimDomains {
    let mut domains = claim_domain_statuses(support, identification.value.as_ref());
    if identification_not_claimed(identification) {
        domains.identification = DomainStatus::NotClaimed;
        domains.evaluated = DomainStatus::Evaluated;
    }
    domains
}

/// Wire spelling of a structural weight basis.
#[must_use]
pub const fn weight_basis_name(basis: StructuralWeightBasisWire) -> &'static str {
    match basis {
        StructuralWeightBasisWire::PosteriorProbability => "posterior_probability",
        StructuralWeightBasisWire::CompletionEnumeration => "completion_enumeration",
        StructuralWeightBasisWire::CallerSuppliedClassPrior => "caller_supplied_class_prior",
        StructuralWeightBasisWire::PosteriorWithDeclaredClassPrior => {
            "posterior_with_declared_class_prior"
        }
        StructuralWeightBasisWire::SampledClassMeasure => "sampled_class_measure",
        StructuralWeightBasisWire::PredictiveStacking => "predictive_stacking",
    }
}

/// Mass-conservation check for structural mixtures.
///
/// # Errors
///
/// Any mass outside `[0, 1]`, a non-finite value, or a sum that is not 1
/// within `1e-12`.
pub fn validate_mixture_masses(
    identified: f64,
    unidentified: f64,
    unevaluable: f64,
    incomplete_search: f64,
) -> Result<(), IoError> {
    validate_mixture_masses_within(
        [identified, unidentified, unevaluable, incomplete_search],
        1e-12,
    )
}

/// [`validate_mixture_masses`] with an explicit sum tolerance.
pub(crate) fn validate_mixture_masses_within(
    masses: [f64; 4],
    tolerance: f64,
) -> Result<(), IoError> {
    if masses.iter().any(|mass| !mass.is_finite() || *mass < 0.0 || *mass > 1.0) {
        return Err(IoError::Convert("mixture masses must be finite and inside [0, 1]".into()));
    }
    let sum: f64 = masses.iter().sum();
    if (sum - 1.0).abs() > tolerance {
        return Err(IoError::Convert(format!("mixture masses must sum to 1 (got {sum})")));
    }
    Ok(())
}

pub(in crate::contract_section) fn require_nested_digest(
    unresolved: &mut Vec<ContractReason>,
    label: ContractReason,
    nested: Option<[u8; 32]>,
    advertised: Option<&[u8; 32]>,
) {
    let agrees = match (nested, advertised) {
        (Some(got), Some(want)) => got == *want,
        (None, None) => true,
        (None, Some(_)) | (Some(_), None) => false,
    };
    if !agrees {
        unresolved.push(label);
    }
}

pub(in crate::contract_section) fn claim_id_matches(
    contract: &AnalysisResultContractWire,
    claim: &ClaimSectionWire,
    body: &AnalysisResultWire,
) -> bool {
    let Ok(result) = result_digest(body) else {
        return false;
    };
    matches!(
        claim_digest(&ClaimIdentityWire::new(contract.seal, claim, result)),
        Ok(id) if id.as_bytes() == &claim.claim_id
    )
}

pub(in crate::contract_section) fn claim_value_matches_body(
    claim: &ClaimSectionWire,
    body: &AnalysisResultWire,
) -> bool {
    match (claim.value_bits, body.estimate) {
        (Some(bits), Some(estimate)) if bits == estimate.to_bits() => true,
        (None, None) => true,
        _ => false,
    }
}

pub(in crate::contract_section) fn identification_product_matches_body(
    product: &IdentificationProductWire,
    body: &AnalysisResultWire,
) -> bool {
    product.status == body.identification.status
        && product.derivation_rules.iter().map(String::as_str).eq(body
            .identification
            .derivation
            .iter()
            .map(|step| step.rule.as_str()))
        && product.required_assumptions == body.identification.required_assumptions
        && cbor_eq(&product.estimands, &body.identification.estimands)
        && cbor_eq(&product.arena, &body.identification.arena)
}

pub(in crate::contract_section) fn cbor_eq<T: Serialize>(left: &T, right: &T) -> bool {
    match (crate::to_cbor(left), crate::to_cbor(right)) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}

pub(in crate::contract_section) fn require_present<T>(
    unresolved: &mut Vec<ContractReason>,
    label: ContractReason,
    payload: Option<&T>,
) {
    if payload.is_none() {
        unresolved.push(label);
    }
}

pub(in crate::contract_section) fn require_slot<T>(
    unresolved: &mut Vec<ContractReason>,
    reason: ContractReason,
    slot: &SlotSectionWire<T>,
) {
    if validate_slot(reason.as_str(), slot).is_err() {
        unresolved.push(reason);
    }
}

pub(in crate::contract_section) fn require_payload_digest<T>(
    unresolved: &mut Vec<ContractReason>,
    label: ContractReason,
    payload: Option<&T>,
    advertised: Option<&[u8; 32]>,
    digest: impl FnOnce(&T) -> Result<SemanticDigest, IoError>,
) {
    let Some(payload) = payload else {
        return;
    };
    match (digest(payload), advertised) {
        (Ok(got), Some(want)) if got.as_bytes() == want => {}
        _ if unresolved.contains(&label) => {}
        _ => unresolved.push(label),
    }
}

/// An analysis-result artifact read and checked for integrity, with nothing recomputed.
///
/// Loading decodes the header, body and contract section and rehashes every stored payload
/// against its advertised digest. It never replays a number: [`AnalysisResultLoad::replay`] does
/// that, on request, for a result that did not come from the loading process.
#[derive(Clone, Debug)]
pub struct AnalysisResultLoad {
    /// Decoded header.
    pub header: AnalysisResultHeader,
    /// Decoded body.
    pub body: AnalysisResultWire,
    /// Contract section, when present and well-formed enough to decode.
    pub contract: Option<AnalysisResultContractWire>,
    /// BLAKE3 of the received artifact bytes.
    pub artifact_digest: [u8; 32],
    /// Why the artifact is not intact: a missing, unreadable or unrecognized contract section,
    /// or a stored payload that disagrees with its digest. Empty when it is intact.
    pub integrity: Vec<Arc<str>>,
    artifact: EncodedArtifact,
}

impl AnalysisResultLoad {
    /// Whether the contract section is present, recognized and agrees with its digests.
    #[must_use]
    pub fn is_intact(&self) -> bool {
        self.integrity.is_empty()
    }

    /// Recompute the published numbers from the evidence the contract carries.
    ///
    /// An artifact that is not intact has nothing to replay and reports its integrity reasons.
    #[must_use]
    pub fn replay(&self, options: &ReplayOptions) -> ReplayReport {
        let Some(contract) =
            self.contract.as_ref().filter(|contract| contract.format == CONTRACT_SECTION_FORMAT)
        else {
            return ReplayReport {
                integrity: self.integrity.clone(),
                not_replayable: Vec::new(),
                mismatches: Vec::new(),
            };
        };
        // The witness is read only for a contract that declares an operation to replay with it.
        let held: Option<HeldSource> = declares_source_replay(contract, &self.body)
            .then(|| hold_source_section(&self.artifact, &options.source.witness))
            .flatten();
        let source = held.as_ref().map(|held| held.replay(&options.source));
        let (integrity, replayed) = contract_unresolved_split(
            &self.header,
            &self.body,
            contract,
            &options.limits,
            source.as_ref(),
        );
        let (not_replayable, mismatches): (Vec<_>, Vec<_>) =
            publish_reasons(replayed).into_iter().partition(is_gap);
        ReplayReport { integrity: publish_reasons(integrity), not_replayable, mismatches }
    }
}

fn declares_source_replay(
    contract: &AnalysisResultContractWire,
    body: &AnalysisResultWire,
) -> bool {
    contract.program.as_ref().is_some_and(|program| program.checked_dr_lowering.is_some())
        || super::survival_replay::declares_survival_replay(contract, body)
        || super::longitudinal_replay::declares_longitudinal_replay(contract, body)
}

/// Reasons that name a retained lowering or fit the artifact does not carry, besides every
/// `dependencies.*` reason.
const MISSING_RETAINED_EVIDENCE: [&str; 4] = [
    "checked_aipw.row_binding",
    "program.checked_aipw_lowering",
    "program.checked_linear_adjustment_lowering",
    "program.functional_effect_response_grid",
];

/// A gap names evidence the artifact does not carry; every other replay finding is a number or
/// binding that was recomputed and does not agree.
fn is_gap(reason: &Arc<str>) -> bool {
    reason.starts_with("dependencies.") || MISSING_RETAINED_EVIDENCE.contains(&reason.as_ref())
}

/// Cells a requested replay admits: ten times the bound the implicit paths keep.
const REQUESTED_REPLAY_CELLS: usize = 10 * crate::distribution_replay::MAX_REPLAY_CELLS;
/// Evaluator operations a requested replay performs: ten times the implicit bound.
const REQUESTED_REPLAY_OPERATIONS: usize = 10 * crate::distribution_replay::MAX_REPLAY_OPERATIONS;
/// Working memory a requested source replay may admit.
const REQUESTED_REPLAY_MEMORY_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// What a replay may spend. A replay is always asked for, so its defaults are larger than the
/// bounds of the implicit paths: the cost is never a surprise on a result the caller just made.
#[derive(Clone, Debug)]
pub struct ReplayOptions {
    /// Bounds of the finite-discrete replay.
    pub limits: crate::distribution_replay::ReplayLimits,
    /// Bounds of the replay of a carried full-source witness.
    pub source: SourceReplayBounds,
}

impl Default for ReplayOptions {
    fn default() -> Self {
        Self {
            limits: crate::distribution_replay::ReplayLimits {
                max_cells: REQUESTED_REPLAY_CELLS,
                max_operations: REQUESTED_REPLAY_OPERATIONS,
            },
            source: SourceReplayBounds {
                memory_bytes: REQUESTED_REPLAY_MEMORY_BYTES,
                ..SourceReplayBounds::default()
            },
        }
    }
}

/// The outcome of replaying a loaded result.
///
/// Three kinds of finding, kept apart: the artifact is not intact (`integrity`), a part cannot
/// be replayed because the evidence is not carried (`not_replayable`), or a recomputed part
/// does not agree with the published one (`mismatches`). All three empty means every part the
/// artifact publishes was replayed and agrees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayReport {
    /// Integrity reasons: see [`AnalysisResultLoad::integrity`].
    pub integrity: Vec<Arc<str>>,
    /// Parts with no replay, or whose evidence the artifact does not carry.
    pub not_replayable: Vec<Arc<str>>,
    /// Parts that were recomputed and differ, or whose bindings do not hold.
    pub mismatches: Vec<Arc<str>>,
}

impl ReplayReport {
    /// Every published part replayed and agrees.
    #[must_use]
    pub fn replayed(&self) -> bool {
        self.integrity.is_empty() && self.not_replayable.is_empty() && self.mismatches.is_empty()
    }

    /// Something was recomputed and disagrees, or the artifact is not intact.
    #[must_use]
    pub fn failed(&self) -> bool {
        !self.integrity.is_empty() || !self.mismatches.is_empty()
    }
}

/// Read analysis-result bytes and check their integrity, replaying nothing.
///
/// # Errors
///
/// Wrong artifact kind, missing header/body, or invalid CBOR.
pub fn load_analysis_result(bytes: &[u8]) -> Result<AnalysisResultLoad, IoError> {
    let (artifact, header, body) = crate::decode_analysis_result_artifact(bytes)?;
    let artifact_digest = payload_digest("analysis_result.bytes", bytes);
    let (contract, integrity) = match super::decode_analysis_result_contract(&artifact) {
        Err(_) | Ok(None) => (None, vec![Arc::from(CONTRACT_SECTION)]),
        Ok(Some(contract)) if contract.format != CONTRACT_SECTION_FORMAT => {
            (Some(contract), vec![Arc::from("contract_format")])
        }
        Ok(Some(contract)) => {
            // A load checks what the producer sealed: reasons the producer omits by design
            // (absent lowerings and other replay inputs) are replay findings, not integrity.
            let integrity = publish_reasons(producer_encoding_unresolved(
                &contract,
                verify_stored_payloads(&contract),
            ));
            (Some(contract), integrity)
        }
    };
    Ok(AnalysisResultLoad { header, body, contract, artifact_digest, integrity, artifact })
}

/// As [`load_analysis_result`], admitting only the artifact the consumer retained.
///
/// The bytes bind to `retained`
/// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`load_analysis_result`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn load_analysis_result_expecting(
    bytes: &[u8],
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
) -> Result<AnalysisResultLoad, IoError> {
    crate::retained_artifact::load_expecting(bytes, retained, load_analysis_result)
}

/// Replay analysis-result bytes without caller context.
///
/// Decode failures are errors. Missing or unreplayable contracts are
/// successful consumptions whose [`AcceptanceReport`] does not accept them as a replayed
/// program. A caller that only reads the result uses [`load_analysis_result`], which replays
/// nothing.
///
/// # Errors
///
/// Wrong artifact kind, missing header/body, or invalid CBOR.
pub fn replay_analysis_result(bytes: &[u8]) -> Result<AnalysisResultConsumption, IoError> {
    replay_analysis_result_within(bytes, &crate::distribution_replay::ReplayLimits::default())
}

/// As [`replay_analysis_result`], admitting only the artifact the consumer retained.
///
/// The bytes bind to `retained`
/// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`replay_analysis_result`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn replay_analysis_result_expecting(
    bytes: &[u8],
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
) -> Result<AnalysisResultConsumption, IoError> {
    crate::retained_artifact::load_expecting(bytes, retained, replay_analysis_result)
}

/// [`replay_analysis_result`] with the finite-discrete replay held to the caller's
/// [`ReplayLimits`](crate::distribution_replay::ReplayLimits) instead of the defaults.
///
/// # Errors
///
/// As [`replay_analysis_result`].
pub fn replay_analysis_result_within(
    bytes: &[u8],
    limits: &crate::distribution_replay::ReplayLimits,
) -> Result<AnalysisResultConsumption, IoError> {
    consume_with_source_bounds(bytes, limits, &SourceReplayBounds::default())
}

/// As [`replay_analysis_result_within`], admitting only the artifact the consumer retained.
///
/// The bytes bind to `retained`
/// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`replay_analysis_result_within`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn replay_analysis_result_within_expecting(
    bytes: &[u8],
    limits: &crate::distribution_replay::ReplayLimits,
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
) -> Result<AnalysisResultConsumption, IoError> {
    crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
        replay_analysis_result_within(bytes, limits)
    })
}

/// [`replay_analysis_result`] with the replay of a carried full-source witness held to the
/// caller's [`SourceReplayBounds`] instead of the defaults.
///
/// [`replay_analysis_result`] uses the witness the same way under the default bounds; this
/// entry exists to bound the witness, the replay's working memory and its cancellation. An
/// artifact without a witness, or whose contract declares no replayable operation, is consumed
/// exactly as without one.
///
/// # Errors
///
/// As [`replay_analysis_result`].
pub fn replay_analysis_result_with_source(
    bytes: &[u8],
    bounds: &SourceReplayBounds,
) -> Result<AnalysisResultConsumption, IoError> {
    consume_with_source_bounds(bytes, &crate::distribution_replay::ReplayLimits::default(), bounds)
}

/// As [`replay_analysis_result_with_source`], admitting only the artifact the consumer retained.
///
/// The bytes bind to `retained`
/// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`replay_analysis_result_with_source`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn replay_analysis_result_with_source_expecting(
    bytes: &[u8],
    bounds: &SourceReplayBounds,
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
) -> Result<AnalysisResultConsumption, IoError> {
    crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
        replay_analysis_result_with_source(bytes, bounds)
    })
}

fn consume_with_source_bounds(
    bytes: &[u8],
    limits: &crate::distribution_replay::ReplayLimits,
    bounds: &SourceReplayBounds,
) -> Result<AnalysisResultConsumption, IoError> {
    let (artifact, header, body) = crate::decode_analysis_result_artifact(bytes)?;
    let artifact_digest = payload_digest("analysis_result.bytes", bytes);
    let contract = match super::decode_analysis_result_contract(&artifact) {
        Ok(contract) => contract,
        Err(err) => {
            return Ok(AnalysisResultConsumption {
                header,
                body,
                contract: None,
                acceptance: AcceptanceReport::new(
                    true,
                    false,
                    [Arc::from(CONTRACT_SECTION)],
                    storage_ops(),
                    Some(Arc::from(format!("invalid_contract_section:{err}"))),
                ),
                artifact_digest,
                method_provenance: None,
            });
        }
    };
    // The witness is read only for a contract that declares an operation to replay with it.
    let held: Option<HeldSource> = contract
        .as_ref()
        .filter(|contract| declares_source_replay(contract, &body))
        .and_then(|_| hold_source_section(&artifact, &bounds.witness));
    let source = held.as_ref().map(|held| held.replay(bounds));
    let acceptance = accept_contract(&header, &body, contract.as_ref(), limits, source.as_ref());
    // Descriptive and outside acceptance: a section not bound to the declared ids is not read.
    let method_provenance = contract.as_ref().and_then(|contract| {
        crate::decode_method_provenance_section(
            &artifact,
            contract.identifier.as_deref(),
            contract.estimator.as_deref(),
        )
        .ok()
        .flatten()
    });
    Ok(AnalysisResultConsumption {
        header,
        body,
        contract,
        acceptance,
        artifact_digest,
        method_provenance,
    })
}

pub(in crate::contract_section) fn accept_contract(
    header: &AnalysisResultHeader,
    body: &AnalysisResultWire,
    contract: Option<&AnalysisResultContractWire>,
    limits: &crate::distribution_replay::ReplayLimits,
    source: Option<&super::dr_replay::SourceReplay<'_>>,
) -> AcceptanceReport {
    let Some(contract) = contract else {
        return AcceptanceReport::new(
            true,
            false,
            [Arc::from(CONTRACT_SECTION)],
            storage_ops(),
            Some(Arc::from("missing_contract_section")),
        );
    };
    if contract.format != CONTRACT_SECTION_FORMAT {
        return AcceptanceReport::new(
            false,
            false,
            [Arc::from("contract_format")],
            storage_ops(),
            Some(Arc::from("unknown_contract_format")),
        );
    }
    let unresolved =
        publish_reasons(contract_unresolved_with_source(header, body, contract, limits, source));
    let verified = unresolved.is_empty();
    let claim_present = contract.claim.is_some();
    let operations: Arc<[Arc<str>]> = match (verified, claim_present) {
        (true, true) => Arc::from([
            AcceptanceOp::Store.label(),
            AcceptanceOp::Forward.label(),
            AcceptanceOp::ReadBody.label(),
            AcceptanceOp::VerifyContract.label(),
            AcceptanceOp::InspectClaim.label(),
        ]),
        (true, false) => Arc::from([
            AcceptanceOp::Store.label(),
            AcceptanceOp::Forward.label(),
            AcceptanceOp::ReadBody.label(),
            AcceptanceOp::VerifyContract.label(),
        ]),
        (false, _) => storage_ops(),
    };
    let restriction = if !verified {
        Some(Arc::from("unreplayed_contract_references"))
    } else if !claim_present {
        Some(Arc::from("replayed_program_without_claim"))
    } else {
        None
    };
    AcceptanceReport::new(true, verified, unresolved, operations, restriction)
        .with_claim(claim_present)
}

pub(in crate::contract_section) fn validate_slot<T>(
    name: &str,
    slot: &SlotSectionWire<T>,
) -> Result<(), IoError> {
    match (&slot.value, &slot.unavailable) {
        (Some(_), None) | (None, Some(_)) => Ok(()),
        (Some(_), Some(_)) => {
            Err(IoError::Convert(format!("{name} slot cannot be both available and unavailable")))
        }
        (None, None) => Err(IoError::Convert(format!(
            "{name} slot must be available or explicitly unavailable"
        ))),
    }
}

pub(in crate::contract_section) fn storage_ops() -> Arc<[Arc<str>]> {
    Arc::from([
        AcceptanceOp::Store.label(),
        AcceptanceOp::Forward.label(),
        AcceptanceOp::ReadBody.label(),
    ])
}

/// The claim identity a consumer retained independently of the artifact it accepts.
///
/// The consumer obtains the claim id through its own channel (the result it stored, a
/// registry, a signed message from the producer), never from the bytes it is accepting:
/// an artifact cannot supply the identity it is checked against.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[must_use]
pub struct RetainedClaimIdentity {
    /// The claim id the consumer expects.
    pub claim_id: SemanticDigest,
}

impl RetainedClaimIdentity {
    /// The claim id the consumer retained.
    pub const fn new(claim_id: SemanticDigest) -> Self {
        Self { claim_id }
    }
}

/// Accept / verify a claim from bytes under a consumer profile.
///
/// Reuses [`replay_analysis_result`] / [`super::verify::verify_contract_against_body`]. Unknown
/// required features refuse claim acceptance; storage/forwarding remains allowed. The claim is
/// not bound to an identity the consumer retained, so any claim that replays is accepted;
/// [`accept_claim_expecting`] also requires it to be the claim the consumer holds.
///
/// # Errors
///
/// Wrong artifact kind, missing header/body, or invalid CBOR.
#[deprecated(
    since = "3.1.0",
    note = "accepts any claim that replays; use accept_claim_expecting with the claim id the consumer retained"
)]
pub fn accept_claim(
    bytes: &[u8],
    profile: &ConsumerProfile,
) -> Result<(AnalysisResultConsumption, HandoffReceipt), IoError> {
    accept(bytes, profile, None)
}

/// Accept / verify a claim from bytes under a consumer profile, against the claim identity
/// the consumer retained.
///
/// As [`accept_claim`], and a claim that replays is accepted only when its replayed claim id
/// binds to `expected` ([`crate::bound_identity::bind`]):
/// [`AcceptanceReport::accepts_as_bound_claim`] then holds. Another claim is restricted to
/// storage and forwarding with the reason `claim_identity_mismatch`.
///
/// # Errors
///
/// Wrong artifact kind, missing header/body, or invalid CBOR.
pub fn accept_claim_expecting(
    bytes: &[u8],
    profile: &ConsumerProfile,
    expected: &RetainedClaimIdentity,
) -> Result<(AnalysisResultConsumption, HandoffReceipt), IoError> {
    accept(bytes, profile, Some(expected))
}

fn accept(
    bytes: &[u8],
    profile: &ConsumerProfile,
    expected: Option<&RetainedClaimIdentity>,
) -> Result<(AnalysisResultConsumption, HandoffReceipt), IoError> {
    let mut consumed = replay_analysis_result(bytes)?;
    let claim_id = receipt_input(&consumed);
    if !profile.understands(AcceptanceOp::VerifyContract.as_str())
        || !profile.understands(AcceptanceOp::InspectClaim.as_str())
    {
        consumed.acceptance = AcceptanceReport::opaque_storage();
        return Ok((consumed, HandoffReceipt::opaque_forward(claim_id, profile.id.clone())));
    }
    if !consumed.acceptance.recognized {
        return Ok((consumed, HandoffReceipt::opaque_forward(claim_id, profile.id.clone())));
    }
    if let Some(missing) = unknown_required_features(&consumed, profile) {
        consumed.acceptance = AcceptanceReport::new(
            false,
            false,
            [Arc::from(missing)],
            storage_ops(),
            Some(Arc::from("unknown_required_feature")),
        );
        return Ok((consumed, HandoffReceipt::opaque_forward(claim_id, profile.id.clone())));
    }
    if let Some(expected) = expected {
        bind_retained_claim(&mut consumed, expected);
    }
    let handoff = if consumed.acceptance.accepts_as_claim() {
        HandoffReceipt::lossless(claim_id, profile.id.clone())
    } else {
        let mut omitted: Vec<Arc<str>> = Vec::new();
        if !consumed.acceptance.unresolved.is_empty() {
            omitted.push(Arc::from("replayed_references"));
        }
        if !consumed.acceptance.claim_present {
            omitted.push(Arc::from("claim"));
        }
        HandoffReceipt::new(
            claim_id,
            None,
            profile.id.clone(),
            "restricted_accept",
            [AcceptanceOp::Bytes.label(), AcceptanceOp::ReadBody.label()],
            omitted,
            consumed.acceptance.unresolved.clone(),
            [AcceptanceOp::AcceptAsClaim.label()],
        )
    };
    let allowed: Vec<Arc<str>> = consumed
        .acceptance
        .supported_operations
        .iter()
        .filter(|op| profile.understands(op))
        .cloned()
        .collect();
    consumed.acceptance.supported_operations = Arc::from(allowed);
    Ok((consumed, handoff))
}

/// Bind a replayed claim to the claim identity the consumer retained.
///
/// Does nothing unless the artifact replayed and carries a claim. Then the replayed claim id,
/// recomputed from the claim during replay, is bound to `expected` with
/// [`crate::bound_identity::bind`]: on a match the acceptance records the claim as bound
/// ([`AcceptanceReport::accepts_as_bound_claim`]); otherwise it is restricted to storage and
/// forwarding with the reason `claim_identity_mismatch`.
pub fn bind_retained_claim(
    consumed: &mut AnalysisResultConsumption,
    expected: &RetainedClaimIdentity,
) {
    if !(consumed.acceptance.accepts_as_replayed_program() && consumed.acceptance.claim_present) {
        return;
    }
    let presented = crate::bound_identity::BoundIdentity::claim(receipt_input(consumed));
    let retained = crate::bound_identity::ExpectedIdentity::claim(expected.claim_id);
    match crate::bound_identity::bind(
        crate::bound_identity::IdentitySlot::Claim,
        &presented,
        Some(&retained),
    ) {
        Ok(crate::bound_identity::BoundMatch::Bound { .. }) => {
            consumed.acceptance = consumed.acceptance.clone().with_claim_bound();
        }
        Ok(crate::bound_identity::BoundMatch::NotRequired { .. }) | Err(_) => {
            consumed.acceptance = AcceptanceReport::new(
                true,
                true,
                [Arc::from("claim_identity")],
                storage_ops(),
                Some(Arc::from("claim_identity_mismatch")),
            )
            .with_claim(true);
        }
    }
}

pub(in crate::contract_section) fn unknown_required_features(
    consumed: &AnalysisResultConsumption,
    profile: &ConsumerProfile,
) -> Option<String> {
    if !profile.understands("contract.v1") {
        return Some("contract.v1".into());
    }
    let contract = consumed.contract.as_ref()?;
    if let Some(claim) = &contract.claim {
        let feature = format!("claim.{}", claim.kind);
        if !profile.understands(&feature) {
            return Some(feature);
        }
    }
    if !profile.understands("reasoning.four_slots") {
        return Some("reasoning.four_slots".into());
    }
    None
}

/// Receipt input: the claim id when the artifact carries a claim, otherwise
/// the digest of the received bytes. A zero id is never synthesized.
pub(in crate::contract_section) fn receipt_input(
    consumed: &AnalysisResultConsumption,
) -> SemanticDigest {
    consumed
        .contract
        .as_ref()
        .and_then(|contract| contract.claim.as_ref())
        .map_or(SemanticDigest::from_bytes(consumed.artifact_digest), |claim| {
            SemanticDigest::from_bytes(claim.claim_id)
        })
}

/// JSON-compatible host projection. `null`, `0`, `unknown`, and `unsupported` stay distinct.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ClaimHostProjection {
    /// Claim digest hex, when a claim section exists.
    pub claim_id: Option<String>,
    /// Claim kind, when present.
    pub kind: Option<String>,
    /// Point bits as a number, explicit absence as JSON `null`, else a distinct token.
    pub value: serde_json::Value,
    /// Identification domain status, or JSON `null` when no claim exists.
    pub identification_domain: serde_json::Value,
    /// Support domain status.
    pub support_domain: serde_json::Value,
    /// Evaluated domain status.
    pub evaluated_domain: serde_json::Value,
    /// Whether required semantics were recognized.
    pub recognized: bool,
    /// Whether the receiver accepts a usable causal claim.
    pub accepts_as_claim: bool,
}

/// Project a consumed artifact for host JSON. Inspection does not fetch or run callbacks.
#[must_use]
pub fn project_claim_host(consumed: &AnalysisResultConsumption) -> ClaimHostProjection {
    let Some(contract) = consumed.contract.as_ref() else {
        return unsupported_host(consumed, false);
    };
    let Some(claim) = contract.claim.as_ref() else {
        return unsupported_host(consumed, consumed.acceptance.accepts_as_claim());
    };
    let value = match (claim.kind.as_str(), claim.value_bits) {
        // A non-finite point estimate is not JSON-representable; it must not collapse into the
        // `null` that means an explicitly absent value.
        ("point", Some(bits)) => serde_json::Number::from_f64(f64::from_bits(bits)).map_or_else(
            || serde_json::Value::String("non_finite".into()),
            serde_json::Value::Number,
        ),
        ("point", None) => serde_json::Value::Null,
        ("bounds" | "incomplete", _) => serde_json::Value::String("unbounded".into()),
        ("refusal", _) => serde_json::Value::String("unsupported".into()),
        (_, _) => serde_json::Value::String("unknown".into()),
    };
    // Domains are re-derived from rehashed reasoning slots; when references do
    // not verify, the stored strings are the sender's say-so and are not shown.
    let domain = |stored: &str| {
        if consumed.acceptance.replayed_references {
            serde_json::Value::String(stored.to_owned())
        } else {
            serde_json::Value::Null
        }
    };
    ClaimHostProjection {
        claim_id: Some(antecedent_core::to_hex(&claim.claim_id)),
        kind: Some(claim.kind.clone()),
        value,
        identification_domain: domain(&claim.identification_domain),
        support_domain: domain(&claim.support_domain),
        evaluated_domain: domain(&claim.evaluated_domain),
        recognized: consumed.acceptance.recognized,
        accepts_as_claim: consumed.acceptance.accepts_as_claim(),
    }
}

pub(in crate::contract_section) fn unsupported_host(
    consumed: &AnalysisResultConsumption,
    accepts: bool,
) -> ClaimHostProjection {
    ClaimHostProjection {
        claim_id: None,
        kind: None,
        value: serde_json::Value::String("unsupported".into()),
        identification_domain: serde_json::Value::Null,
        support_domain: serde_json::Value::Null,
        evaluated_domain: serde_json::Value::Null,
        recognized: consumed.acceptance.recognized,
        accepts_as_claim: accepts,
    }
}

/// Lossy scalar view plus a handoff that cannot impersonate the complete claim.
#[must_use]
pub fn project_lossy_scalar(
    consumed: &AnalysisResultConsumption,
) -> (ClaimHostProjection, HandoffReceipt) {
    let mut view = project_claim_host(consumed);
    view.identification_domain = serde_json::Value::Null;
    view.support_domain = serde_json::Value::Null;
    view.evaluated_domain = serde_json::Value::Null;
    view.accepts_as_claim = false;
    let claim_id = receipt_input(consumed);
    (view, HandoffReceipt::lossy_scalar(claim_id, "restricted"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gap(reason: &str) -> bool {
        is_gap(&Arc::from(reason))
    }

    #[test]
    fn missing_evidence_is_not_replayable_and_a_recomputed_difference_is_a_mismatch() {
        assert!(gap("dependencies.checked_conditional_effect_operation"));
        assert!(gap("program.checked_aipw_lowering"));
        assert!(gap("program.functional_effect_response_grid"));
        assert!(!gap("program.checked_aipw_lowering.target"));
        assert!(!gap("program.functional_effect_response_grid.member_value"));
        assert!(!gap("claim.id"));
    }

    #[test]
    fn a_requested_replay_may_spend_more_than_the_implicit_paths() {
        let requested = ReplayOptions::default();
        let implicit = crate::distribution_replay::ReplayLimits::default();
        assert!(requested.limits.max_cells > implicit.max_cells);
        assert!(requested.limits.max_operations > implicit.max_operations);
        assert!(requested.source.memory_bytes > SourceReplayBounds::default().memory_bytes);
    }

    #[test]
    fn gap_classifies_missing_dependency_and_program_evidence_but_not_nested_recomputed_values() {
        assert!(gap("dependencies.checked_conditional_effect_operation"));
        assert!(gap("program.checked_aipw_lowering"));
        assert!(gap("program.functional_effect_response_grid"));
        assert!(!gap("program.checked_aipw_lowering.target"));
        assert!(!gap("program.functional_effect_response_grid.member_value"));
        assert!(!gap("claim.id"));
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn contract_section_consume_expecting_binds_the_retained_bytes() {
        let bytes: &[u8] = b"not an artifact";
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // load_analysis_result_expecting
        assert_eq!(
            format!("{:?}", load_analysis_result_expecting(bytes, &retained).err()),
            format!("{:?}", load_analysis_result(bytes).err()),
        );
        let refused = format!("{:?}", load_analysis_result_expecting(bytes, &other).err());
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // replay_analysis_result_expecting
        assert_eq!(
            format!("{:?}", replay_analysis_result_expecting(bytes, &retained).err()),
            format!("{:?}", replay_analysis_result(bytes).err()),
        );
        let refused = format!("{:?}", replay_analysis_result_expecting(bytes, &other).err());
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // replay_analysis_result_within_expecting
        assert_eq!(
            format!(
                "{:?}",
                replay_analysis_result_within_expecting(
                    bytes,
                    &crate::distribution_replay::ReplayLimits::default(),
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                replay_analysis_result_within(
                    bytes,
                    &crate::distribution_replay::ReplayLimits::default()
                )
                .err()
            ),
        );
        let refused = format!(
            "{:?}",
            replay_analysis_result_within_expecting(
                bytes,
                &crate::distribution_replay::ReplayLimits::default(),
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // replay_analysis_result_with_source_expecting
        assert_eq!(
            format!(
                "{:?}",
                replay_analysis_result_with_source_expecting(
                    bytes,
                    &SourceReplayBounds::default(),
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                replay_analysis_result_with_source(bytes, &SourceReplayBounds::default()).err()
            ),
        );
        let refused = format!(
            "{:?}",
            replay_analysis_result_with_source_expecting(
                bytes,
                &SourceReplayBounds::default(),
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }
}
