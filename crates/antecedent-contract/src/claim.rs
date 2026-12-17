//! Portable claim envelope over a compiled contract and one result.
//!
//! A program defines an analysis. A claim records what a particular
//! execution or supported derivation concludes. Receiving bytes,
//! understanding semantics, verifying dependencies, and being able to
//! execute remain separate states.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod world_point;
pub use world_point::{
    CheckedWorldPoint, CheckedWorldPointError, CheckedWorldPointLimits, WorldPointParent,
    admit_composition_targets, compose_checked_world_points, composition_claim_premises_identity,
    quote_claim_premises,
};

use std::sync::Arc;

use crate::provenance::{ProvenanceGraph, ProvenanceNode};
use crate::reasoning::ReasoningView;
use antecedent_core::identity::CanonicalWriter;
use antecedent_core::named_variants;
use antecedent_core::scientific_target::{ScientificTarget, TargetForm};
use antecedent_core::{CalibrationBasis, ContractIdentities, SemanticDigest};

/// Kind of value a claim carries. Refusals and bounds are first-class.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum ClaimKind {
    /// Scalar point estimate.
    Point,
    /// Identified-set bounds.
    Bounds,
    /// Probability-weighted mixture.
    Mixture,
    /// Function-valued response.
    Response,
    /// Structured held-out policy-value comparison (not a scalar treatment effect).
    PolicyValue,
    /// Structured refusal.
    Refusal,
    /// Incomplete contract with explicit obligations.
    Incomplete,
    /// Noncausal association, regression or prediction. Identification is not
    /// claimed, so the claim never reads as an intervention effect.
    Associational,
}

named_variants! {
    ClaimKind {
        Point => "point",
        Bounds => "bounds",
        Mixture => "mixture",
        Response => "response",
        PolicyValue => "policy_value",
        Refusal => "refusal",
        Incomplete => "incomplete",
        Associational => "associational",
    }
}

impl ClaimKind {
    /// Whether the kind states something about an intervention.
    ///
    /// An associational claim describes the observed joint law and nothing
    /// more; it ranks no action and is never counted as an effect.
    #[must_use]
    pub const fn is_causal(self) -> bool {
        !matches!(self, Self::Associational)
    }
}

/// Status of a requested coordinate relative to a claim.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum DomainStatus {
    /// Identified at this coordinate.
    Identified,
    /// Empirically supported at this coordinate.
    Supported,
    /// Actually evaluated at this coordinate.
    Evaluated,
    /// Outside the declared domain.
    OutsideScope,
    /// An empirical check at this coordinate ran and failed.
    Contradicted,
    /// Unknown; not a failed support and not an executable guarantee.
    Unknown,
    /// Supported only under a declared adjustment that changed what the answer covers or how
    /// it weights the data: an overlap clip that binds, or a trim that excluded rows. The
    /// claim holds for that adjusted target; a host relays the limit with the answer.
    Limited,
    /// Identification is not claimed: the claim is noncausal by construction,
    /// so there is nothing to identify. Not a failed or missing identification.
    NotClaimed,
}

named_variants! {
    DomainStatus {
        Identified => "identified",
        Supported => "supported",
        Evaluated => "evaluated",
        OutsideScope => "outside_scope",
        Contradicted => "contradicted",
        Unknown => "unknown",
        Limited => "limited",
        NotClaimed => "not_claimed",
    }
}

impl DomainStatus {
    /// Whether the status asserts something (identified, supported, evaluated).
    #[must_use]
    const fn is_positive(self) -> bool {
        matches!(self, Self::Identified | Self::Supported | Self::Evaluated)
    }
}

/// Separate identification / support / evaluation domains.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct ClaimDomains {
    /// Identification domain status.
    pub identification: DomainStatus,
    /// Empirical support domain status.
    pub support: DomainStatus,
    /// Actually evaluated domain status.
    pub evaluated: DomainStatus,
}

impl ClaimDomains {
    /// Construct the three domain statuses.
    #[must_use]
    pub const fn new(
        identification: DomainStatus,
        support: DomainStatus,
        evaluated: DomainStatus,
    ) -> Self {
        Self { identification, support, evaluated }
    }
}

/// Versioned claim envelope. Scientific payload encodings stay in `antecedent-io`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ClaimEnvelope {
    /// Claim id (content-addressed from the envelope fields).
    pub claim_id: SemanticDigest,
    /// Program / target / inference identities this claim references.
    pub identities: ContractIdentities,
    /// Result kind.
    pub kind: ClaimKind,
    /// Scalar value when [`ClaimKind::Point`]; `None` is explicit absence.
    pub value: Option<f64>,
    /// Outcome scale / units, when known.
    pub outcome_units: Option<Arc<str>>,
    /// Four reasoning slots.
    pub reasoning: ReasoningView,
    /// Domain statuses.
    pub domains: ClaimDomains,
    /// Producer / execution lineage digest, when an execution exists.
    pub execution: Option<SemanticDigest>,
    /// Evidence / dependency references (artifact ids, fixture names).
    pub evidence: Arc<[Arc<str>]>,
    /// Calibration slot recorded at claim time.
    pub calibration: CalibrationView,
    /// Attested custom-validator evidence.
    pub attested: Arc<[AttestedEvidence]>,
}

/// Simulations behind the returned-interval coverage of a matched design.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntervalCounts {
    /// All simulated panels, including refusals.
    pub attempted: u32,
    /// Simulations producing a finite interval.
    pub returned: u32,
    /// Returned intervals that contain the known effect.
    pub covered: u32,
}

/// Calibration slot projected onto a claim.
#[derive(Clone, Debug, PartialEq)]
pub struct CalibrationView {
    /// Counts for the exact design when published by its measurement.
    pub interval_counts: Option<IntervalCounts>,
    /// `calibrated` | `outside_measured_scope` | `measured_below_nominal` | `not_measured`.
    pub status: Arc<str>,
    /// Governing coverage record id.
    pub record_id: Option<Arc<str>>,
    /// Reason code when not calibrated.
    pub reason: Option<Arc<str>>,
    /// Smallest row count the governing record measured.
    pub scope_n: Option<u64>,
    /// Record dependence label.
    pub scope_dependence: Option<Arc<str>>,
    /// Commit the governing record was measured at.
    pub calibration_sha: Option<Arc<str>>,
    /// Largest row count the governing record measured.
    pub scope_n_max: Option<u64>,
    /// Nominal level of the governing record.
    pub nominal: Option<f64>,
    /// Coverage the governing record observed.
    pub observed: Option<f64>,
    /// Match key and scope facts the slot was computed from.
    pub basis: Option<CalibrationBasis>,
    /// Slots of further intervals reported beside the primary one.
    pub secondary: Arc<[CalibrationView]>,
}

impl Default for CalibrationView {
    fn default() -> Self {
        Self {
            interval_counts: None,
            status: Arc::from("not_measured"),
            record_id: None,
            reason: Some(Arc::from(antecedent_core::reason_code!("not_executed"))),
            scope_n: None,
            scope_dependence: None,
            calibration_sha: None,
            scope_n_max: None,
            nominal: None,
            observed: None,
            basis: None,
            secondary: Arc::from([]),
        }
    }
}

/// Caller-attested evidence (custom validators or an external estimate).
#[derive(Clone, Debug, PartialEq)]
pub struct AttestedEvidence {
    /// Validator name, or the caller-supplied learner label.
    pub name: Arc<str>,
    /// Evidence kind (`custom_validator` or `external_estimate`).
    pub kind: Arc<str>,
    /// Whether the validator passed.
    pub passed: bool,
    /// Refuted ATE, when reported.
    pub refuted_ate: Option<f64>,
    /// Comparison value, when reported.
    pub comparison: Option<f64>,
    /// Whether the result is informative.
    pub informative: bool,
    /// Failure condition, when reported.
    pub failure_condition: Option<Arc<str>>,
    /// Always false — attested evidence is not re-verifiable.
    pub reverifiable: bool,
    /// Digest of the caller-supplied learner config, when this is an external estimate.
    pub config_digest: Option<Arc<str>>,
    /// Digest of the caller-supplied estimate payload, when this is an external estimate.
    pub payload_digest: Option<Arc<str>>,
}

impl ClaimEnvelope {
    /// Construct a claim envelope.
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        reason = "all-fields constructor of a public record; the arguments are the record own fields, so a parameter struct would only restate it"
    )]
    pub fn new(
        claim_id: SemanticDigest,
        identities: ContractIdentities,
        kind: ClaimKind,
        value: Option<f64>,
        outcome_units: Option<Arc<str>>,
        reasoning: ReasoningView,
        domains: ClaimDomains,
        execution: Option<SemanticDigest>,
        evidence: impl Into<Arc<[Arc<str>]>>,
    ) -> Self {
        Self {
            claim_id,
            identities,
            kind,
            value,
            outcome_units,
            reasoning,
            domains,
            execution,
            evidence: evidence.into(),
            calibration: CalibrationView::default(),
            attested: Arc::from([]),
        }
    }
}

/// Receiving-system acceptance report. Distinct from byte storage.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent acceptance facts a receiving system reads separately, not a state machine"
)]
pub struct AcceptanceReport {
    /// Whether required semantic features were recognized.
    pub recognized: bool,
    /// Whether the referenced identities and sections were replayed and agree.
    pub replayed_references: bool,
    /// Unresolved dependencies.
    pub unresolved: Arc<[Arc<str>]>,
    /// Operations the receiver can perform.
    pub supported_operations: Arc<[Arc<str>]>,
    /// Why acceptance is restricted or refused.
    pub restriction: Option<Arc<str>>,
    /// Whether the replayed artifact carries a claim over an execution.
    /// A replayed program without a claim is not an accepted claim.
    pub claim_present: bool,
    /// Whether the claim was bound to an identity the consumer retained independently of
    /// the artifact. Replay alone never binds it.
    pub claim_bound: bool,
}

impl AcceptanceReport {
    /// Construct a receiving-system report.
    #[must_use]
    pub fn new(
        recognized: bool,
        replayed_references: bool,
        unresolved: impl Into<Arc<[Arc<str>]>>,
        supported_operations: impl Into<Arc<[Arc<str>]>>,
        restriction: Option<Arc<str>>,
    ) -> Self {
        Self {
            recognized,
            replayed_references,
            unresolved: unresolved.into(),
            supported_operations: supported_operations.into(),
            restriction,
            claim_present: false,
            claim_bound: false,
        }
    }

    /// Record whether the artifact carries a claim.
    #[must_use]
    pub const fn with_claim(mut self, present: bool) -> Self {
        self.claim_present = present;
        self
    }

    /// Record that the claim was bound to the consumer's retained identity.
    #[must_use]
    pub const fn with_claim_bound(mut self) -> Self {
        self.claim_bound = true;
        self
    }

    /// Opaque storage/forwarding without interpretation.
    #[must_use]
    pub fn opaque_storage() -> Self {
        Self {
            recognized: false,
            replayed_references: false,
            unresolved: Arc::from([Arc::from("required_semantics")]),
            supported_operations: Arc::from([Arc::from("store"), Arc::from("forward")]),
            restriction: Some(Arc::from("opaque_envelope")),
            claim_present: false,
            claim_bound: false,
        }
    }

    /// Whether every part of the artifact was replayed and agrees, and it carries a claim.
    ///
    /// [`Self::accepts_as_replayed_program`] with a claim present; it reports what replay
    /// recomputed, not that the claim is the one its consumer meant. For that, see
    /// [`Self::accepts_as_bound_claim`].
    #[must_use]
    pub fn accepts_as_claim(&self) -> bool {
        self.accepts_as_replayed_program() && self.claim_present
    }

    /// Whether the replayed claim is also the claim its consumer retained: accepted by
    /// `accept_claim_expecting` against an identity held independently of the artifact.
    #[must_use]
    pub fn accepts_as_bound_claim(&self) -> bool {
        self.accepts_as_claim() && self.claim_bound
    }

    /// Whether every part of the artifact was replayed and agrees, with or without a claim.
    ///
    /// Distinct from storage/forwarding. Artifacts without a contract
    /// section remain readable but do not pass this check.
    #[must_use]
    pub fn accepts_as_replayed_program(&self) -> bool {
        self.recognized && self.replayed_references && self.unresolved.is_empty()
    }
}

/// Handoff / loss receipt. Chained receipts accumulate unresolved losses.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct HandoffReceipt {
    /// Input claim id. A derivation records its first parent here; the complete
    /// parent set is [`DerivedClaim::parents`].
    pub input: SemanticDigest,
    /// Output claim id, when a claim was produced.
    pub output: Option<SemanticDigest>,
    /// Consumer capability profile id.
    pub consumer: Arc<str>,
    /// Transformation rule applied.
    pub rule: Arc<str>,
    /// Fields / sections retained.
    pub retained: Arc<[Arc<str>]>,
    /// Fields / sections omitted.
    pub omitted: Arc<[Arc<str>]>,
    /// Unresolved references after the handoff.
    pub unresolved: Arc<[Arc<str>]>,
    /// Operations no longer available.
    pub unavailable_operations: Arc<[Arc<str>]>,
}

impl HandoffReceipt {
    /// Construct a handoff / loss receipt.
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        reason = "all-fields constructor of a public record; the arguments are the record own fields, so a parameter struct would only restate it"
    )]
    pub fn new(
        input: SemanticDigest,
        output: Option<SemanticDigest>,
        consumer: impl Into<Arc<str>>,
        rule: impl Into<Arc<str>>,
        retained: impl Into<Arc<[Arc<str>]>>,
        omitted: impl Into<Arc<[Arc<str>]>>,
        unresolved: impl Into<Arc<[Arc<str>]>>,
        unavailable_operations: impl Into<Arc<[Arc<str>]>>,
    ) -> Self {
        Self {
            input,
            output,
            consumer: consumer.into(),
            rule: rule.into(),
            retained: retained.into(),
            omitted: omitted.into(),
            unresolved: unresolved.into(),
            unavailable_operations: unavailable_operations.into(),
        }
    }

    /// Lossless exchange: every required field retained, output is the same claim.
    #[must_use]
    pub fn lossless(input: SemanticDigest, consumer: impl Into<Arc<str>>) -> Self {
        Self::new(
            input,
            Some(input),
            consumer,
            "lossless_exchange",
            [
                Arc::from("claim.envelope"),
                Arc::from("identities"),
                Arc::from("reasoning"),
                Arc::from("domains"),
            ],
            [],
            [],
            [],
        )
    }

    /// Lossy scalar view: may reference a complete claim, cannot impersonate it.
    #[must_use]
    pub fn lossy_scalar(input: SemanticDigest, consumer: impl Into<Arc<str>>) -> Self {
        Self::new(
            input,
            Some(input),
            consumer,
            "scalar_view",
            [Arc::from("value"), Arc::from("claim.id")],
            [
                Arc::from("unidentified_mass"),
                Arc::from("reasoning"),
                Arc::from("domains"),
                Arc::from("identities"),
            ],
            [],
            [Arc::from("accept_as_claim"), Arc::from("re_estimate")],
        )
    }

    /// Opaque storage / forward without interpreting required semantics.
    #[must_use]
    pub fn opaque_forward(input: SemanticDigest, consumer: impl Into<Arc<str>>) -> Self {
        Self::new(
            input,
            Some(input),
            consumer,
            "opaque_forward",
            [Arc::from("bytes")],
            [Arc::from("required_semantics")],
            [Arc::from("required_semantics")],
            [
                Arc::from("accept_as_claim"),
                Arc::from("inspect_claim"),
                Arc::from("verify_contract"),
            ],
        )
    }

    /// Whether the output is the same claim with no required meaning omitted.
    ///
    /// The envelope, identities, reasoning and domains must each be explicitly
    /// retained. A derived claim has a new id and is never equivalent to its parent.
    #[must_use]
    pub fn equivalent_claim(&self) -> bool {
        self.omitted.is_empty()
            && self.unresolved.is_empty()
            && self.output == Some(self.input)
            && ["claim.envelope", "identities", "reasoning", "domains"]
                .iter()
                .all(|required| self.retained.iter().any(|field| field.as_ref() == *required))
    }

    /// Accumulate losses from `self` then `next`.
    ///
    /// Omissions, unresolved obligations and unavailable operations only grow
    /// along a chain; a later hop cannot restore what an earlier one lost, so
    /// complete forwarding hops preserve the other hop's retained fields. Between
    /// other hops, only exact field names declared retained by both are established,
    /// excluding everything omitted. Receipts about
    /// different claims (`self.output != Some(next.input)`) do not describe one
    /// path, so the chain retains no established fields, records
    /// `chain_discontinuity` as unresolved, and is never equivalent to the claim.
    #[must_use]
    pub fn chain(&self, next: &Self) -> Self {
        let omitted = merge_unique(&self.omitted, &next.omitted);
        // A complete forwarding hop preserves the other hop's declared fields,
        // including granular fields such as `value` within the full envelope.
        // Otherwise only names explicitly retained at both hops are established.
        let contiguous = self.output == Some(next.input);
        let first_complete = self.equivalent_claim();
        let next_complete = next.equivalent_claim();
        let candidates = if next_complete { &self.retained } else { &next.retained };
        let retained: Arc<[Arc<str>]> = candidates
            .iter()
            .filter(|field| {
                chain_retains(
                    contiguous,
                    first_complete,
                    next_complete,
                    self.retained.iter().any(|first| first == *field),
                    omitted.iter().any(|lost| lost == *field),
                )
            })
            .cloned()
            .collect();
        let mut unresolved = merge_unique(&self.unresolved, &next.unresolved);
        if !contiguous {
            unresolved = merge_unique(&unresolved, &[Arc::from("chain_discontinuity")]);
        }
        Self {
            input: self.input,
            output: next.output,
            consumer: next.consumer.clone(),
            rule: next.rule.clone(),
            retained,
            omitted,
            unresolved,
            unavailable_operations: merge_unique(
                &self.unavailable_operations,
                &next.unavailable_operations,
            ),
        }
    }
}

/// Whether a chain of two hops establishes a field its candidate hop declared
/// retained: the hops describe one path, either hop is complete or the first
/// hop also retained the field, and no hop omitted it.
#[allow(
    clippy::fn_params_excessive_bools,
    reason = "the retention kernel is translated by Aeneas and proved over its five boolean inputs"
)]
const fn chain_retains(
    contiguous: bool,
    first_complete: bool,
    next_complete: bool,
    retained_by_first: bool,
    omitted: bool,
) -> bool {
    contiguous && (first_complete || next_complete || retained_by_first) && !omitted
}

fn merge_unique(left: &[Arc<str>], right: &[Arc<str>]) -> Arc<[Arc<str>]> {
    let mut out: Vec<Arc<str>> = left.to_vec();
    for item in right {
        if !out.iter().any(|existing| existing == item) {
            out.push(item.clone());
        }
    }
    Arc::from(out)
}

/// Which of the three claim domains is being asked about.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum ClaimDomainAxis {
    /// Identification domain.
    Identification,
    /// Empirical support domain.
    Support,
    /// Actually evaluated domain.
    Evaluated,
}

impl ClaimDomainAxis {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Identification => "identification",
            Self::Support => "support",
            Self::Evaluated => "evaluated",
        }
    }
}

/// Supported composition that may produce a derived claim. Comparison is not synthesis.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum ClaimOperation {
    /// Expose differences without pooling.
    Compare,
    /// Contrast requiring a supported joint uncertainty contract.
    Contrast,
    /// Aggregate requiring a supported joint inference contract.
    Aggregate,
    /// Retarget within an existing certified derivation.
    Retarget,
    /// Pool / synthesize. Unsupported; not transport.
    Pool,
}

impl ClaimOperation {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compare => "compare",
            Self::Contrast => "contrast",
            Self::Aggregate => "aggregate",
            Self::Retarget => "retarget",
            Self::Pool => "pool",
        }
    }

    /// Whether this operation synthesizes a new supported claim.
    #[must_use]
    pub const fn synthesizes(self) -> bool {
        matches!(self, Self::Contrast | Self::Aggregate | Self::Pool)
    }
}

/// Compatibility report for one claim operation. Matching names are insufficient.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct ClaimCompatibility {
    /// Requested operation.
    pub operation: ClaimOperation,
    /// Whether the stated parent premises are compatible. Synthesis additionally
    /// requires checked target and arithmetic verification.
    pub compatible: bool,
    /// Unresolved obligations (alignment, mapping, identity disagreement).
    pub unresolved: Arc<[Arc<str>]>,
    /// Why the operation is restricted or refused.
    pub restriction: Option<Arc<str>>,
}

impl ClaimCompatibility {
    /// Construct a compatibility report.
    #[must_use]
    pub fn new(
        operation: ClaimOperation,
        compatible: bool,
        unresolved: impl Into<Arc<[Arc<str>]>>,
        restriction: Option<Arc<str>>,
    ) -> Self {
        Self { operation, compatible, unresolved: unresolved.into(), restriction }
    }
}

/// Declared dependence between evidence sources. Unknown is explicit.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum EvidenceDependence {
    /// Distinct snapshots with a declared independence.
    Independent,
    /// Shared snapshot, units, draws, or forwarded duplicate.
    Shared,
    /// Dependence not declared. Not an independence default.
    Unknown,
}

impl EvidenceDependence {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::Shared => "shared",
            Self::Unknown => "unknown",
        }
    }
}

/// Shared-evidence identity without raw-data disclosure.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct SharedEvidenceRef {
    /// Data-snapshot identity.
    pub snapshot: SemanticDigest,
    /// Identification / graph-origin identity.
    pub graph_origin: SemanticDigest,
    /// Prior-origin label, when a mapping exists.
    pub prior_origin: Option<Arc<str>>,
    /// Joint-draw / covariance / replicate alignment, when declared.
    pub alignment: Option<Arc<str>>,
    /// Dependence declaration. Forwarding one claim twice is [`EvidenceDependence::Shared`].
    pub dependence: EvidenceDependence,
}

impl SharedEvidenceRef {
    /// Project evidence identity from a claim's existing identity layers.
    #[must_use]
    pub fn from_claim(claim: &ClaimEnvelope) -> Self {
        Self {
            snapshot: claim.identities.data_snapshot,
            graph_origin: claim.identities.identification,
            prior_origin: claim.evidence.iter().find(|item| item.starts_with("prior:")).cloned(),
            alignment: claim
                .evidence
                .iter()
                .find(|item| item.starts_with("alignment:") || alignment_kind(item).is_some())
                .cloned(),
            dependence: EvidenceDependence::Unknown,
        }
    }

    /// Same snapshot is one source. Matching identification is same premises, not same data.
    #[must_use]
    pub fn same_source(&self, other: &Self) -> bool {
        self.snapshot == other.snapshot
    }

    /// Forwarding the same claim id is a shared source, never independence.
    #[must_use]
    pub fn forwarded_duplicate(left: SemanticDigest, right: SemanticDigest) -> bool {
        left == right
    }
}

/// Freshness as of a receiver's last verified snapshot. Timestamps do not support.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct ClaimFreshness {
    /// The claim was valid for the snapshot that produced it. Freshness never
    /// revokes this: withdrawal and supersession preserve the original claim and
    /// only change [`Self::currently_applicable`].
    pub historically_valid: bool,
    /// `Some` when the receiver has a current snapshot; `None` when offline.
    pub currently_applicable: Option<bool>,
    /// Local runtime readiness. Distinct from scientific applicability.
    pub locally_ready: bool,
    /// Replacement claim, when recorded.
    pub superseded_by: Option<SemanticDigest>,
    /// Explicit withdrawal. Original claim is preserved.
    pub withdrawn: bool,
    /// Snapshot the receiver last verified. Offline reports this, not "current".
    pub as_of_snapshot: Option<SemanticDigest>,
}

impl ClaimFreshness {
    /// Bind freshness to versioned dependencies. No timestamp argument.
    #[must_use]
    pub fn of(
        claim: &ClaimEnvelope,
        last_verified_snapshot: Option<SemanticDigest>,
        current_snapshot: Option<SemanticDigest>,
        superseded_by: Option<SemanticDigest>,
        withdrawn: bool,
        locally_ready: bool,
    ) -> Self {
        // Withdrawal and supersession are known facts about the claim, not readings
        // of a snapshot: they make it inapplicable even for an offline receiver.
        let currently_applicable = if withdrawn || superseded_by.is_some() {
            Some(false)
        } else {
            current_snapshot.map(|snapshot| snapshot == claim.identities.data_snapshot)
        };
        Self {
            historically_valid: true,
            currently_applicable,
            locally_ready,
            superseded_by,
            withdrawn,
            as_of_snapshot: last_verified_snapshot,
        }
    }
}

/// Consumer capability profile. Storage/forwarding is not claim acceptance.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct ConsumerProfile {
    /// Stable profile id (`full`, `restricted`, `forwarding`).
    pub id: Arc<str>,
    /// Semantic features this consumer can interpret.
    pub features: Arc<[Arc<str>]>,
}

impl ConsumerProfile {
    /// Sender / full receiver: current contract + every claim kind.
    #[must_use]
    pub fn full() -> Self {
        Self::with_features(
            "full",
            &[
                "store",
                "forward",
                "read_body",
                "verify_contract",
                "inspect_claim",
                "contract.v1",
                "claim.point",
                "claim.bounds",
                "claim.mixture",
                "claim.response",
                "claim.refusal",
                "claim.incomplete",
                "reasoning.four_slots",
            ],
        )
    }

    /// Restricted consumer: point claims only. Unknown required features refuse acceptance.
    #[must_use]
    pub fn restricted() -> Self {
        Self::with_features(
            "restricted",
            &[
                "store",
                "forward",
                "read_body",
                "verify_contract",
                "inspect_claim",
                "contract.v1",
                "claim.point",
                "reasoning.four_slots",
            ],
        )
    }

    /// Forwarding consumer: byte storage only. Cannot accept a usable claim.
    #[must_use]
    pub fn forwarding() -> Self {
        Self::with_features("forwarding", &["store", "forward"])
    }

    fn with_features(id: &'static str, features: &[&'static str]) -> Self {
        Self { id: Arc::from(id), features: features.iter().copied().map(Arc::from).collect() }
    }

    /// Whether this profile interprets `feature`.
    #[must_use]
    pub fn understands(&self, feature: &str) -> bool {
        self.features.iter().any(|known| &**known == feature)
    }
}

/// Host operation names. Adapters call existing facade / consume seams.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum HostOperation {
    /// Cheap inspect. Does not identify.
    Inspect,
    /// Accept / verify a claim from bytes.
    AcceptClaim,
    /// Ask whether a coordinate is identified / supported / evaluated.
    CheckDomain,
    /// Compare / contrast / aggregate / retarget compatibility.
    CheckCompatibility,
    /// Transformation preview.
    PreviewTransform,
    /// Checked transformation apply.
    ApplyTransform,
    /// Capability / blocker report.
    ExplainBlockers,
    /// Execute against a bound snapshot.
    Execute,
    /// Export a contracted artifact.
    Export,
}

impl HostOperation {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Inspect => "inspect",
            Self::AcceptClaim => "accept_claim",
            Self::CheckDomain => "check_domain",
            Self::CheckCompatibility => "check_compatibility",
            Self::PreviewTransform => "preview_transform",
            Self::ApplyTransform => "apply_transform",
            Self::ExplainBlockers => "explain_blockers",
            Self::Execute => "execute",
            Self::Export => "export",
        }
    }
}

/// Derived claim recorded on the existing [`ProvenanceGraph`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct DerivedClaim {
    /// Derived envelope. Parents are not retroactively strengthened.
    pub claim: ClaimEnvelope,
    /// Parent claim ids.
    pub parents: Arc<[SemanticDigest]>,
    /// Transformation / operation identity.
    pub operation: ClaimOperation,
    /// Ancestry. Unique ids, no cycles; unresolved external parents are recorded.
    pub provenance: ProvenanceGraph,
    /// Derivation receipt.
    pub receipt: HandoffReceipt,
}

/// Outcome of a claimed composition. Unsupported synthesis keeps parents intact.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum DerivedClaimOutcome {
    /// Supported derivation with parent receipts.
    Derived(Box<DerivedClaim>),
    /// Comparison-only: differences without a pooled claim.
    Comparison(ClaimCompatibility),
    /// Typed refusal. Parent claim ids are unchanged.
    Refused {
        /// Why the composition is refused.
        restriction: Arc<str>,
        /// Parent claim ids, intact.
        parents: Arc<[SemanticDigest]>,
        /// Compatibility report when one was computed.
        compatibility: Option<ClaimCompatibility>,
    },
}

impl ClaimEnvelope {
    /// Status of one domain axis.
    #[must_use]
    pub const fn domain(&self, axis: ClaimDomainAxis) -> DomainStatus {
        match axis {
            ClaimDomainAxis::Identification => self.domains.identification,
            ClaimDomainAxis::Support => self.domains.support,
            ClaimDomainAxis::Evaluated => self.domains.evaluated,
        }
    }

    /// Shared-evidence identity projected from existing layers.
    #[must_use]
    pub fn evidence_ref(&self) -> SharedEvidenceRef {
        SharedEvidenceRef::from_claim(self)
    }

    /// Freshness as of the receiver's last verified snapshot.
    #[must_use]
    pub fn freshness(
        &self,
        last_verified_snapshot: Option<SemanticDigest>,
        current_snapshot: Option<SemanticDigest>,
        superseded_by: Option<SemanticDigest>,
        withdrawn: bool,
        locally_ready: bool,
    ) -> ClaimFreshness {
        ClaimFreshness::of(
            self,
            last_verified_snapshot,
            current_snapshot,
            superseded_by,
            withdrawn,
            locally_ready,
        )
    }

    /// Compatibility of `self` and `other` for `operation`.
    #[must_use]
    pub fn compatibility(&self, other: &Self, operation: ClaimOperation) -> ClaimCompatibility {
        claim_compatibility(&[self, other], operation, None)
    }
}

/// Compatibility for a parent set. Identity disagreement and missing alignment refuse.
#[must_use]
pub fn claim_compatibility(
    parents: &[&ClaimEnvelope],
    operation: ClaimOperation,
    alignment: Option<&str>,
) -> ClaimCompatibility {
    if parents.is_empty() {
        return ClaimCompatibility::new(
            operation,
            false,
            [Arc::from("parents")],
            Some(Arc::from("need_parent_claims")),
        );
    }
    if parents.len() < 2 && operation != ClaimOperation::Retarget {
        return ClaimCompatibility::new(
            operation,
            false,
            [Arc::from("parents")],
            Some(Arc::from("need_two_claims")),
        );
    }
    let mut unresolved = Vec::new();
    let first = parents[0];
    for parent in parents.iter().skip(1) {
        if parent.identities.observation != first.identities.observation {
            unresolved.push(Arc::from("observation"));
        }
        if parent.outcome_units != first.outcome_units {
            unresolved.push(Arc::from("outcome_units"));
        }
    }
    match operation {
        ClaimOperation::Compare => {
            ClaimCompatibility::new(operation, unresolved.is_empty(), unresolved, None)
        }
        ClaimOperation::Retarget => {
            let product = first.identities.identification_product;
            let same_product = product.is_some()
                && parents.iter().all(|parent| parent.identities.identification_product == product);
            if !same_product {
                unresolved.push(Arc::from("identification_product"));
            }
            let restriction =
                (!same_product).then(|| Arc::from("retarget_requires_shared_product"));
            ClaimCompatibility::new(operation, unresolved.is_empty(), unresolved, restriction)
        }
        ClaimOperation::Contrast | ClaimOperation::Aggregate => {
            if !alignment_is_supported(parents, alignment) {
                unresolved.push(Arc::from("alignment"));
            }
            let restriction = unresolved
                .iter()
                .any(|item| &**item == "alignment")
                .then(|| Arc::from("marginal_intervals_do_not_determine_contrast"));
            ClaimCompatibility::new(operation, unresolved.is_empty(), unresolved, restriction)
        }
        ClaimOperation::Pool => ClaimCompatibility::new(
            operation,
            false,
            [Arc::from("transport")],
            Some(Arc::from("unsupported_synthesis")),
        ),
    }
}

/// Alignment kinds a claim may declare for a joint uncertainty contract.
const ALIGNMENT_KINDS: [&str; 3] = ["joint_draws", "covariance", "replicate_ids"];

/// Kind of an alignment evidence string (`kind` or `kind:<id>`, optionally `alignment:`-prefixed).
fn alignment_kind(value: &str) -> Option<&str> {
    let stripped = value.strip_prefix("alignment:").unwrap_or(value);
    let kind = stripped.split_once(':').map_or(stripped, |(kind, _)| kind);
    ALIGNMENT_KINDS.contains(&kind).then_some(kind)
}

/// The shared-draw identity of an alignment declaration: `<kind>:<id>` with a non-empty id.
///
/// A bare kind names a mechanism but not *which* draw set, so it cannot show that
/// two claims share one.
fn alignment_token(value: &str) -> Option<&str> {
    let stripped = value.strip_prefix("alignment:").unwrap_or(value);
    let (kind, id) = stripped.split_once(':')?;
    (ALIGNMENT_KINDS.contains(&kind) && !id.is_empty()).then_some(stripped)
}

/// Alignment is supported only when every parent declares the same draw set
/// (`kind:id` equality) and was computed on the same data snapshot: replicates
/// from different snapshots are unrelated draws however they are labelled.
fn alignment_is_supported(parents: &[&ClaimEnvelope], alignment: Option<&str>) -> bool {
    let snapshot = parents.first().map(|parent| parent.identities.data_snapshot);
    if parents.iter().any(|parent| Some(parent.identities.data_snapshot) != snapshot) {
        return false;
    }
    let parent_alignments: Vec<Option<String>> = parents
        .iter()
        .map(|parent| parent.evidence_ref().alignment.map(|item| item.to_string()))
        .collect();
    let parent_tokens: Vec<Option<&str>> =
        parent_alignments.iter().map(|item| item.as_deref().and_then(alignment_token)).collect();
    let Some(expected) = alignment
        .and_then(alignment_token)
        .or_else(|| parent_tokens.iter().copied().flatten().next())
    else {
        return false;
    };
    parent_tokens.iter().all(|item| *item == Some(expected))
}

/// Compare parent claims or relay one parent's verified content with optional domain weakening.
///
/// A caller-supplied contrast or aggregate envelope carries no arithmetic proof and
/// is refused. Use the facade's checked Study claim composer to construct a new
/// target and point from retained prepared programs and trusted parent envelopes.
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "The bounded composition keeps its dependent validation steps together."
)]
pub fn compose_claims(
    parents: &[&ClaimEnvelope],
    operation: ClaimOperation,
    derived: Option<ClaimEnvelope>,
    alignment: Option<&str>,
) -> DerivedClaimOutcome {
    let parent_ids: Arc<[SemanticDigest]> = parents.iter().map(|parent| parent.claim_id).collect();
    if operation == ClaimOperation::Compare {
        return DerivedClaimOutcome::Comparison(claim_compatibility(parents, operation, alignment));
    }
    let compatibility = claim_compatibility(parents, operation, alignment);
    if !compatibility.compatible {
        return refuse_derived(
            compatibility.restriction.clone().unwrap_or_else(|| Arc::from("incompatible_claims")),
            parent_ids,
            Some(compatibility),
        );
    }
    let Some(mut derived) = derived else {
        return refuse_derived("missing_derived_envelope", parent_ids, Some(compatibility));
    };
    if matches!(operation, ClaimOperation::Contrast | ClaimOperation::Aggregate) {
        return refuse_derived(
            "derived_value_requires_verified_operation",
            parent_ids,
            Some(compatibility),
        );
    }
    if let Some(restriction) = derived_departs_from_parents(parents, &derived, operation) {
        return refuse_derived(restriction, parent_ids, Some(compatibility));
    }
    if operation == ClaimOperation::Retarget {
        // No verifier accompanies this legacy call. Relay one parent's content,
        // allowing only explicit weakening of positive domain statuses to unknown.
        if parents.len() != 1 {
            return refuse_derived("retarget_requires_one_parent", parent_ids, Some(compatibility));
        }
        let parent = parents[0];
        if derived.identities != parent.identities
            || derived.kind != parent.kind
            || derived.value.map(f64::to_bits) != parent.value.map(f64::to_bits)
            || derived.outcome_units != parent.outcome_units
            || derived.reasoning != parent.reasoning
            || derived.execution != parent.execution
            || derived.evidence != parent.evidence
            || derived.calibration != parent.calibration
            || derived.attested != parent.attested
        {
            return refuse_derived(
                "retarget_requires_unchanged_parent",
                parent_ids,
                Some(compatibility),
            );
        }
        for axis in
            [ClaimDomainAxis::Identification, ClaimDomainAxis::Support, ClaimDomainAxis::Evaluated]
        {
            if !domain_change_allowed(parent.domain(axis), derived.domain(axis)) {
                return refuse_derived(
                    "retarget_invalid_domain_change",
                    parent_ids,
                    Some(compatibility),
                );
            }
        }
        let mut identity = CanonicalWriter::new("antecedent.in_process.retarget_relay.v1");
        identity
            .bytes(parent.claim_id.as_bytes())
            .text(derived.domains.identification.as_str())
            .text(derived.domains.support.as_str())
            .text(derived.domains.evaluated.as_str());
        derived.claim_id = SemanticDigest::from_bytes(identity.finish());
    }
    let mut provenance = ProvenanceGraph::new();
    for parent in parents {
        let node = provenance_node(parent.claim_id, operation.as_str(), &[]);
        if provenance.try_push(node).is_err() {
            return refuse_derived("provenance_parent", parent_ids, Some(compatibility));
        }
    }
    let parent_hex: Vec<Arc<str>> =
        parents.iter().map(|parent| Arc::from(parent.claim_id.to_hex())).collect();
    if provenance
        .try_push(provenance_node(derived.claim_id, operation.as_str(), &parent_hex))
        .is_err()
    {
        return refuse_derived("provenance_cycle_or_duplicate", parent_ids, Some(compatibility));
    }
    let omitted_domains: Vec<Arc<str>> = if operation == ClaimOperation::Retarget {
        [ClaimDomainAxis::Identification, ClaimDomainAxis::Support, ClaimDomainAxis::Evaluated]
            .into_iter()
            .filter(|axis| parents[0].domain(*axis) != derived.domain(*axis))
            .map(|axis| Arc::from(format!("domains.{}", axis.as_str())))
            .collect()
    } else {
        Vec::new()
    };
    DerivedClaimOutcome::Derived(Box::new(DerivedClaim {
        receipt: HandoffReceipt::new(
            parents[0].claim_id,
            Some(derived.claim_id),
            operation.as_str(),
            "derive",
            [Arc::from("claim.envelope"), Arc::from("parents"), Arc::from("provenance")],
            omitted_domains,
            provenance
                .validate()
                .map_or_else(|_| vec![Arc::from("provenance")], |missing| missing.to_vec()),
            if operation == ClaimOperation::Retarget {
                vec![Arc::from("portable_export")]
            } else {
                vec![]
            },
        ),
        claim: derived,
        parents: parent_ids,
        operation,
        provenance,
    }))
}

fn refuse_derived(
    restriction: impl Into<Arc<str>>,
    parents: Arc<[SemanticDigest]>,
    compatibility: Option<ClaimCompatibility>,
) -> DerivedClaimOutcome {
    DerivedClaimOutcome::Refused { restriction: restriction.into(), parents, compatibility }
}

/// Why `derived` is not a supported derivation of `parents`, if it is not.
///
/// A retarget stays within its parents' certified derivation: identification
/// premises and product are unchanged. No derivation may drop an
/// identification slot a parent reported, raise identified mass, or claim a
/// domain status a parent did not hold.
fn derived_departs_from_parents(
    parents: &[&ClaimEnvelope],
    derived: &ClaimEnvelope,
    operation: ClaimOperation,
) -> Option<&'static str> {
    if operation == ClaimOperation::Retarget
        && parents.iter().any(|parent| {
            parent.identities.identification != derived.identities.identification
                || parent.identities.identification_product
                    != derived.identities.identification_product
        })
    {
        return Some("retarget_changes_identification");
    }
    // A derivation may weaken a causal claim to a noncausal one but never
    // the reverse: no operation turns an association into a causal statement.
    if parents.iter().any(|parent| associational_derives_causal(parent.kind, derived.kind)) {
        return Some("associational_parent_derives_causal_claim");
    }
    // A retarget must carry its parent's kind and reasoning unchanged, and its
    // own checks refuse any other kind, an added identification slot and any
    // other domain change, each with its own reason. These rules hold every
    // other derivation to the same standing order.
    let relay = operation == ClaimOperation::Retarget;
    if !relay && parents.iter().any(|parent| non_value_derives_value(parent.kind, derived.kind)) {
        return Some("non_value_parent_derives_value_claim");
    }
    if !relay
        && identification_slot_added(
            parents.iter().all(|parent| parent.reasoning.identification.is_available()),
            derived.reasoning.identification.is_available(),
        )
    {
        return Some("derived_adds_identification_slot");
    }
    if let Some(restriction) = identification_strengthened(parents, derived) {
        return Some(restriction);
    }
    let axes =
        [ClaimDomainAxis::Identification, ClaimDomainAxis::Support, ClaimDomainAxis::Evaluated];
    let upgrades = axes.into_iter().any(|axis| {
        parents.iter().any(|parent| domain_upgraded(parent.domain(axis), derived.domain(axis)))
    });
    if upgrades {
        return Some("derived_upgrades_domain");
    }
    let departs = !relay
        && axes.into_iter().any(|axis| {
            parents.iter().any(|parent| domain_departs(parent.domain(axis), derived.domain(axis)))
        });
    departs.then_some("derived_changes_domain")
}

/// Whether a derived claim asserts a positive domain status its parent did not hold.
fn domain_upgraded(parent: DomainStatus, derived: DomainStatus) -> bool {
    derived.is_positive() && parent != derived
}

/// Whether a derived domain status is neither its parent's status nor unknown:
/// any other status says something the parent did not.
fn domain_departs(parent: DomainStatus, derived: DomainStatus) -> bool {
    derived != parent && derived != DomainStatus::Unknown
}

/// Whether a noncausal parent derives a claim that is neither noncausal nor a
/// refusal or an incomplete claim.
const fn associational_derives_causal(parent: ClaimKind, derived: ClaimKind) -> bool {
    matches!(parent, ClaimKind::Associational)
        && !matches!(derived, ClaimKind::Associational | ClaimKind::Refusal | ClaimKind::Incomplete)
}

/// Whether a refusal or an incomplete parent, which carries no value, derives a
/// claim that does.
const fn non_value_derives_value(parent: ClaimKind, derived: ClaimKind) -> bool {
    matches!(parent, ClaimKind::Refusal | ClaimKind::Incomplete)
        && !matches!(derived, ClaimKind::Refusal | ClaimKind::Incomplete)
}

/// Whether a derived claim reports an identification slot although some parent
/// reported none: the slot would assert identification no parent asserted.
const fn identification_slot_added(every_parent_has_slot: bool, derived_has_slot: bool) -> bool {
    derived_has_slot && !every_parent_has_slot
}

/// Identification-slot departures: a dropped slot, malformed masses, more
/// identified mass than a parent, or a stronger status than a parent.
///
/// Comparisons are written so a NaN mass fails them (`!(a <= b)`), never passes.
fn identification_strengthened(
    parents: &[&ClaimEnvelope],
    derived: &ClaimEnvelope,
) -> Option<&'static str> {
    let has_parent_slot =
        parents.iter().any(|parent| parent.reasoning.identification.is_available());
    if !derived.reasoning.identification.is_available() {
        return has_parent_slot.then_some("derived_drops_identification_slot");
    }
    identification_elevated(parents, derived)
}

/// Identification-slot elevations alone: malformed masses, more identified mass
/// than a parent, or a stronger status than a parent. A derived claim that
/// reports no slot, or parents that report none, elevates nothing here.
fn identification_elevated(
    parents: &[&ClaimEnvelope],
    derived: &ClaimEnvelope,
) -> Option<&'static str> {
    let parent_slots: Vec<_> =
        parents.iter().filter_map(|parent| parent.reasoning.identification.as_ref()).collect();
    let derived_slot = derived.reasoning.identification.as_ref()?;
    if parent_slots.is_empty() {
        return None;
    }
    if !derived_slot.masses_are_valid() || parent_slots.iter().any(|slot| !slot.masses_are_valid())
    {
        return Some("identification_masses_invalid");
    }
    if parent_slots.iter().any(|slot| {
        // A non-comparable (NaN) mass is a violation, like a larger one.
        derived_slot
            .identified_mass
            .partial_cmp(&(slot.identified_mass + crate::reasoning::IDENTIFICATION_MONOTONE_SLACK))
            .is_none_or(std::cmp::Ordering::is_gt)
    }) {
        return Some("parents_not_retroactively_strengthened");
    }
    if parent_slots
        .iter()
        .any(|slot| !identification_status_kept_or_lowered(slot.status, derived_slot.status))
    {
        return Some("derived_strengthens_identification_status");
    }
    None
}

/// Why `derived` asserts more standing than every claim it was derived from holds, if it does.
///
/// This is the one rule a derived claim answers to, whatever built it: it may state
/// no stronger kind, identification status or mass, domain status or calibration than its
/// parents, and it keeps every obligation a parent left open. A parent whose assumptions
/// are unavailable is owed an obligation that stands for them, never read as owing none.
/// A derived claim that reports less (an unavailable slot, an unknown domain) is not
/// refused here: dropping standing is a departure ([`compose_claims`] refuses it for a
/// relay), not an elevation.
#[doc(hidden)]
#[must_use]
pub fn derived_exceeds_parents(
    parents: &[&ClaimEnvelope],
    derived: &ClaimEnvelope,
) -> Option<&'static str> {
    if parents.iter().any(|parent| associational_derives_causal(parent.kind, derived.kind)) {
        return Some("associational_parent_derives_causal_claim");
    }
    if identification_slot_added(
        parents.iter().all(|parent| parent.reasoning.identification.is_available()),
        derived.reasoning.identification.is_available(),
    ) {
        return Some("derived_adds_identification_slot");
    }
    if let Some(restriction) = identification_elevated(parents, derived) {
        return Some(restriction);
    }
    let upgrades =
        [ClaimDomainAxis::Identification, ClaimDomainAxis::Support, ClaimDomainAxis::Evaluated]
            .into_iter()
            .any(|axis| {
                parents
                    .iter()
                    .any(|parent| domain_upgraded(parent.domain(axis), derived.domain(axis)))
            });
    if upgrades {
        return Some("derived_upgrades_domain");
    }
    if calibration_elevated(parents, derived) {
        return Some("derived_upgrades_calibration");
    }
    obligations_lost(parents, derived).then_some("derived_drops_parent_obligation")
}

/// Whether a derived claim reads calibrated although some parent does not.
fn calibration_elevated(parents: &[&ClaimEnvelope], derived: &ClaimEnvelope) -> bool {
    const CALIBRATED: &str = "calibrated";
    &*derived.calibration.status == CALIBRATED
        && parents.iter().any(|parent| &*parent.calibration.status != CALIBRATED)
}

/// Whether a derived claim no longer holds an obligation a parent left open.
///
/// Obligations are compared by id, since a derivation re-binds the scope of one it
/// passes on. A derived claim whose own assumptions are unavailable states no
/// obligations, so it loses none that a parent stated only when some parent states one.
fn obligations_lost(parents: &[&ClaimEnvelope], derived: &ClaimEnvelope) -> bool {
    use crate::reasoning::SlotAvailability::{Available, Unavailable};
    let Available(kept) = &derived.reasoning.assumptions else {
        return parents.iter().any(|parent| match &parent.reasoning.assumptions {
            Available(slot) => {
                slot.obligations.iter().any(crate::obligation::ObligationRecord::is_unresolved)
            }
            Unavailable { .. } => false,
        });
    };
    parents.iter().any(|parent| match &parent.reasoning.assumptions {
        Available(slot) => slot
            .obligations
            .iter()
            .filter(|record| record.is_unresolved())
            .any(|record| !kept.obligations.iter().any(|held| held.id == record.id)),
        Unavailable { .. } => {
            !kept.obligations.iter().any(crate::obligation::ObligationRecord::is_unresolved)
        }
    })
}

/// Whether a relayed claim may report `to` at a domain coordinate where its parent
/// reported `from`: the same status, or a positive status weakened to unknown. A
/// relay never asserts a status its parent did not.
fn domain_change_allowed(from: DomainStatus, to: DomainStatus) -> bool {
    from == to || (from.is_positive() && to == DomainStatus::Unknown)
}

/// Whether a derived identification status keeps or lowers its parent's strength.
fn identification_status_kept_or_lowered(
    parent: antecedent_core::identification::IdentificationStatus,
    derived: antecedent_core::identification::IdentificationStatus,
) -> bool {
    derived.strength_rank() <= parent.strength_rank()
}

fn provenance_node(
    claim_id: SemanticDigest,
    operation: &str,
    parents: &[Arc<str>],
) -> ProvenanceNode {
    ProvenanceNode {
        artifact_id: Arc::from(claim_id.to_hex()),
        operation: Arc::from(operation),
        parents: parents.iter().cloned().collect(),
        assumptions: antecedent_core::assumption::AssumptionSet::new(),
        library_version: Arc::from(antecedent_core::VERSION),
        config_digest: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(byte: u8) -> SemanticDigest {
        let mut bytes = [0u8; 32];
        bytes[0] = byte;
        SemanticDigest::from_bytes(bytes)
    }

    #[test]
    fn compare_compatibility_checks_every_parent_coordinate() {
        use ClaimOperation::{Aggregate, Compare, Contrast, Pool, Retarget};
        // Vary independent coordinates across two different parents. The first
        // parent in the presented order must not decide which mismatches count.
        for mask in 0u8..64 {
            let mut first = aligned_claim(1, 16, "alignment:joint_draws:shared");
            first.identities.identification_product = Some(digest(12));
            let mut second = first.clone();
            let mut third = first.clone();
            if mask & 1 != 0 {
                second.identities.observation = digest(90);
            }
            if mask & 2 != 0 {
                third.outcome_units = Some(Arc::from("different units"));
            }
            if mask & 4 != 0 {
                third.identities.observation = digest(91);
            }
            if mask & 8 != 0 {
                second.identities.identification_product = None;
            }
            if mask & 16 != 0 {
                third.identities.data_snapshot = digest(92);
            }
            if mask & 32 != 0 {
                second.evidence = Arc::from([Arc::from("alignment:joint_draws:foreign")]);
            }
            for parents in
                [[&first, &second, &third], [&third, &first, &second], [&second, &third, &first]]
            {
                for operation in [Compare, Contrast, Aggregate, Retarget, Pool] {
                    let result = claim_compatibility(&parents, operation, None);
                    let observation = mask & 5 != 0;
                    let units = mask & 2 != 0;
                    let product = operation == Retarget && mask & 8 != 0;
                    let alignment =
                        matches!(operation, Contrast | Aggregate) && mask & 0b11_0000 != 0;
                    let compatible =
                        operation != Pool && !(observation || units || product || alignment);
                    assert_eq!(
                        result.compatible, compatible,
                        "parent compatibility: {operation:?} {mask}"
                    );
                    let mut expected = Vec::new();
                    if operation == Pool {
                        expected.push("transport");
                    } else {
                        if observation {
                            expected.push("observation");
                        }
                        if units {
                            expected.push("outcome_units");
                        }
                        if product {
                            expected.push("identification_product");
                        }
                        if alignment {
                            expected.push("alignment");
                        }
                    }
                    let mut actual: Vec<&str> =
                        result.unresolved.iter().map(AsRef::as_ref).collect();
                    actual.sort_unstable();
                    actual.dedup();
                    expected.sort_unstable();
                    assert_eq!(actual, expected, "parent reasons: {operation:?} {mask}");
                }
            }
        }
    }

    #[test]
    fn identification_and_departure_compare_all_parents() {
        use antecedent_core::identification::IdentificationStatus::*;
        // Independent order including statuses currently reserved by the estimator.
        let statuses = [
            NotIdentified,
            GraphDependent,
            PartiallyIdentified,
            IdentifiedUnderPriorRestrictions,
            IdentifiedUnderParametricRestrictions,
            NonparametricallyIdentified,
        ];
        let masses = [0.0, 0.5, 1.0];
        let claim = |status, mass| {
            with_identification(sample_claim(1, mass), status, [mass, 1.0 - mass, 0.0, 0.0])
        };
        for (i, &first_status) in statuses.iter().enumerate() {
            for (j, &second_status) in statuses.iter().enumerate() {
                for (k, &child_status) in statuses.iter().enumerate() {
                    for &first_mass in &masses {
                        for &second_mass in &masses {
                            for &child_mass in &masses {
                                let first = claim(first_status, first_mass);
                                let second = claim(second_status, second_mass);
                                let child = claim(child_status, child_mass);
                                let expected =
                                    if child_mass > first_mass || child_mass > second_mass {
                                        Some("parents_not_retroactively_strengthened")
                                    } else if k > i || k > j {
                                        Some("derived_strengthens_identification_status")
                                    } else {
                                        None
                                    };
                                for parents in [[&first, &second], [&second, &first]] {
                                    assert_eq!(
                                        identification_strengthened(&parents, &child),
                                        expected,
                                        "identification order: {i} {j} {k} at {first_mass} {second_mass} {child_mass}"
                                    );
                                    assert_eq!(
                                        derived_departs_from_parents(
                                            &parents,
                                            &child,
                                            ClaimOperation::Aggregate
                                        ),
                                        expected
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        // A domain departure and a mass increase coexist: identification takes precedence.
        let mut first = claim(NonparametricallyIdentified, 0.5);
        first.domains.support = DomainStatus::Supported;
        let second = claim(NonparametricallyIdentified, 1.0);
        let mut child = claim(NonparametricallyIdentified, 1.0);
        child.domains.support = DomainStatus::Supported;
        assert_eq!(
            derived_departs_from_parents(&[&first, &second], &child, ClaimOperation::Aggregate),
            Some("parents_not_retroactively_strengthened")
        );
        child = claim(NonparametricallyIdentified, 0.5);
        child.domains.support = DomainStatus::Supported;
        assert_eq!(
            derived_departs_from_parents(&[&first, &second], &child, ClaimOperation::Aggregate),
            Some("derived_upgrades_domain")
        );
    }

    #[test]
    fn derived_domains_follow_the_standing_order_for_every_status_pair() {
        use DomainStatus::*;
        let statuses = [
            Identified,
            Supported,
            Evaluated,
            OutsideScope,
            Contradicted,
            Unknown,
            Limited,
            NotClaimed,
        ];
        for axis in
            [ClaimDomainAxis::Identification, ClaimDomainAxis::Support, ClaimDomainAxis::Evaluated]
        {
            for parent_status in statuses {
                for derived_status in statuses {
                    let mut parent = sample_claim(1, 1.0);
                    let mut derived = parent.clone();
                    let set = |claim: &mut ClaimEnvelope, status| match axis {
                        ClaimDomainAxis::Identification => claim.domains.identification = status,
                        ClaimDomainAxis::Support => claim.domains.support = status,
                        ClaimDomainAxis::Evaluated => claim.domains.evaluated = status,
                    };
                    set(&mut parent, parent_status);
                    set(&mut derived, derived_status);
                    let positive = matches!(derived_status, Identified | Supported | Evaluated);
                    let expected = if derived_status != parent_status && positive {
                        Some("derived_upgrades_domain")
                    } else if derived_status != parent_status && derived_status != Unknown {
                        Some("derived_changes_domain")
                    } else {
                        None
                    };
                    assert_eq!(
                        derived_departs_from_parents(&[&parent], &derived, ClaimOperation::Compare),
                        expected,
                        "{axis:?}: {parent_status:?} -> {derived_status:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn acceptance_gates_match_the_full_boolean_table() {
        // Independent specification: each gate requires its own inputs. Restrictions and
        // advertised operations are descriptive, not substitutes for replay or binding.
        for bits in 0u8..128 {
            let flag = |n| bits & (1u8 << n) != 0u8;
            let unresolved: Vec<Arc<str>> =
                if flag(2) { vec![] } else { vec![Arc::from("missing")] };
            let operations: Vec<Arc<str>> = if flag(5) { vec![Arc::from("claim")] } else { vec![] };
            let restriction = flag(6).then(|| Arc::from("restricted"));
            let mut report =
                AcceptanceReport::new(flag(0), flag(1), unresolved, operations, restriction);
            report.claim_present = flag(3);
            report.claim_bound = flag(4);
            let replayed = (bits & 0b000_0111) == 0b000_0111;
            let claim = (bits & 0b000_1111) == 0b000_1111;
            let bound = (bits & 0b001_1111) == 0b001_1111;
            assert_eq!(report.accepts_as_replayed_program(), replayed, "{bits:07b}");
            assert_eq!(report.accepts_as_claim(), claim, "{bits:07b}");
            assert_eq!(report.accepts_as_bound_claim(), bound, "{bits:07b}");
            // Every required predicate has a witness against dropping that predicate.
            for dropped in 0..5 {
                let mask = 0b1_1111u8 ^ (1 << dropped);
                if bits & 0b1_1111 == mask {
                    let mutant = bits & mask == mask;
                    assert_ne!(
                        report.accepts_as_bound_claim(),
                        mutant,
                        "dropped predicate {dropped}"
                    );
                }
            }
        }
    }

    #[test]
    fn opaque_storage_is_not_claim_acceptance() {
        let report = AcceptanceReport::opaque_storage();
        assert!(!report.accepts_as_claim());
        assert!(report.supported_operations.iter().any(|op| &**op == "forward"));
    }

    #[test]
    fn chained_receipts_accumulate_losses() {
        let first = HandoffReceipt {
            input: digest(1),
            output: Some(digest(2)),
            consumer: Arc::from("restricted"),
            rule: Arc::from("scalar_view"),
            retained: Arc::from([Arc::from("value")]),
            omitted: Arc::from([Arc::from("unidentified_mass")]),
            unresolved: Arc::from([]),
            unavailable_operations: Arc::from([Arc::from("re_estimate")]),
        };
        let second = HandoffReceipt {
            input: digest(2),
            output: Some(digest(3)),
            consumer: Arc::from("forward"),
            rule: Arc::from("reserialize"),
            retained: Arc::from([Arc::from("value")]),
            omitted: Arc::from([]),
            unresolved: Arc::from([Arc::from("covariance")]),
            unavailable_operations: Arc::from([]),
        };
        let chained = first.chain(&second);
        assert!(!chained.equivalent_claim());
        assert!(chained.omitted.iter().any(|f| &**f == "unidentified_mass"));
        assert!(chained.unresolved.iter().any(|f| &**f == "covariance"));
        let recovered = chained.chain(&HandoffReceipt::lossless(digest(3), "reserialize"));
        assert!(!recovered.equivalent_claim());
        assert!(recovered.omitted.iter().any(|f| &**f == "unidentified_mass"));
    }

    #[test]
    fn lossy_scalar_cannot_impersonate_a_complete_claim() {
        let view = HandoffReceipt::lossy_scalar(digest(1), "restricted");
        assert!(!view.equivalent_claim());
        assert!(view.omitted.iter().any(|field| &**field == "unidentified_mass"));
    }

    #[test]
    fn forwarded_duplicate_is_not_two_sources() {
        let id = digest(9);
        assert!(SharedEvidenceRef::forwarded_duplicate(id, id));
        assert!(!SharedEvidenceRef::forwarded_duplicate(id, digest(8)));
    }

    #[test]
    fn same_source_is_snapshot_not_identification() {
        let left = SharedEvidenceRef {
            snapshot: digest(1),
            graph_origin: digest(2),
            prior_origin: None,
            alignment: None,
            dependence: EvidenceDependence::Unknown,
        };
        let same_graph = SharedEvidenceRef { snapshot: digest(3), ..left.clone() };
        let same_snapshot = SharedEvidenceRef { graph_origin: digest(4), ..left.clone() };
        assert!(!left.same_source(&same_graph));
        assert!(left.same_source(&same_snapshot));
    }

    #[test]
    fn unsupported_pool_refuses_with_parents_intact() {
        let left = sample_claim(1, 0.4);
        let right = sample_claim(2, 0.4);
        let pool = claim_compatibility(&[&left, &right], ClaimOperation::Pool, None);
        assert!(!pool.compatible);
        assert_eq!(pool.restriction.as_deref(), Some("unsupported_synthesis"));
        assert!(pool.unresolved.iter().any(|item| &**item == "transport"));
        let compare = claim_compatibility(&[&left, &right], ClaimOperation::Compare, None);
        assert!(compare.compatible);
        let mut other_units = right.clone();
        other_units.outcome_units = Some(Arc::from("mmol"));
        let units = claim_compatibility(&[&left, &other_units], ClaimOperation::Aggregate, None);
        assert!(!units.compatible);
        assert!(units.unresolved.iter().any(|item| &**item == "outcome_units"));
        match compose_claims(&[&left, &right], ClaimOperation::Pool, None, None) {
            DerivedClaimOutcome::Refused { restriction, parents, .. } => {
                assert_eq!(&*restriction, "unsupported_synthesis");
                assert_eq!(parents.as_ref(), [left.claim_id, right.claim_id]);
            }
            other => panic!("expected refusal, got {other:?}"),
        }
        match compose_claims(&[&left, &right], ClaimOperation::Contrast, None, None) {
            DerivedClaimOutcome::Refused { restriction, .. } => {
                assert_eq!(&*restriction, "marginal_intervals_do_not_determine_contrast");
            }
            other => panic!("expected contrast refusal, got {other:?}"),
        }
        match compose_claims(&[&left, &right], ClaimOperation::Compare, None, None) {
            DerivedClaimOutcome::Comparison(report) => {
                assert!(report.compatible);
                assert!(!report.operation.synthesizes());
            }
            other => panic!("expected comparison, got {other:?}"),
        }
    }

    #[test]
    fn retarget_derived_claim_reuses_provenance_and_refuses_stronger_child() {
        let parent = sample_claim(1, 0.4);
        match compose_claims(&[&parent], ClaimOperation::Retarget, Some(sample_claim(3, 0.4)), None)
        {
            DerivedClaimOutcome::Derived(record) => {
                assert_eq!(record.parents.as_ref(), [parent.claim_id]);
                assert!(!record.receipt.equivalent_claim());
                assert_eq!(&*record.receipt.rule, "derive");
                assert_eq!(&*record.receipt.consumer, "retarget");
                assert!(record.provenance.validate().unwrap().is_empty());
            }
            other => panic!("expected derived retarget, got {other:?}"),
        }
        match compose_claims(&[&parent], ClaimOperation::Retarget, Some(sample_claim(4, 1.0)), None)
        {
            DerivedClaimOutcome::Refused { restriction, parents, .. } => {
                assert_eq!(&*restriction, "parents_not_retroactively_strengthened");
                assert_eq!(parents.as_ref(), [parent.claim_id]);
            }
            other => panic!("expected stronger-child refusal, got {other:?}"),
        }
    }

    #[allow(clippy::too_many_lines, clippy::type_complexity)]
    #[test]
    fn retarget_and_synthesis_refuse_a_child_the_parent_derivation_does_not_license() {
        use crate::reasoning::SlotAvailability;
        let parent = sample_claim(1, 0.4);
        let refused = |child: ClaimEnvelope| match compose_claims(
            &[&parent],
            ClaimOperation::Retarget,
            Some(child),
            None,
        ) {
            DerivedClaimOutcome::Refused { restriction, parents, .. } => {
                assert_eq!(parents.as_ref(), [parent.claim_id]);
                Some(restriction.to_string())
            }
            DerivedClaimOutcome::Derived(_) => None,
            other => panic!("unexpected outcome {other:?}"),
        };

        // A child that departs from the parent derivation is refused with a named restriction.
        let restricted: [(&str, fn(&mut ClaimEnvelope), &str); 4] = [
            (
                "other identification product",
                |child| child.identities.identification_product = Some(digest(99)),
                "retarget_changes_identification",
            ),
            (
                "other identification premises",
                |child| child.identities.identification = digest(98),
                "retarget_changes_identification",
            ),
            (
                "dropped identification slot",
                |child| child.reasoning.identification = SlotAvailability::unavailable("dropped"),
                "derived_drops_identification_slot",
            ),
            (
                "upgraded support domain",
                |child| child.domains.support = DomainStatus::Supported,
                "derived_upgrades_domain",
            ),
        ];
        for (case, mutate, expected) in restricted {
            let mut child = sample_claim(3, 0.4);
            mutate(&mut child);
            assert_eq!(refused(child).as_deref(), Some(expected), "{case}");
        }
        // A weaker evaluated domain is a permitted relay.
        let mut weaker = sample_claim(3, 0.4);
        weaker.domains.evaluated = DomainStatus::Unknown;
        assert_eq!(refused(weaker), None, "weaker evaluated domain");

        // A relay never accepts a child whose content differs from its parent unverified.
        let unverified: [(&str, fn(&mut ClaimEnvelope)); 6] = [
            ("value", |child| child.value = Some(12.0)),
            ("target identity", |child| child.identities.target = digest(99)),
            ("evidence", |child| child.evidence = Arc::from([Arc::from("fabricated")])),
            ("assumptions slot", |child| {
                child.reasoning.assumptions = SlotAvailability::unavailable("changed");
            }),
            ("calibration status", |child| child.calibration.status = Arc::from("calibrated")),
            ("claim kind", |child| child.kind = ClaimKind::Bounds),
        ];
        for (case, mutate) in unverified {
            let mut child = parent.clone();
            mutate(&mut child);
            assert!(refused(child).is_some(), "{case}");
        }
        // The child's own claim id is never kept: the relay is re-identified.
        let mut renamed = parent.clone();
        renamed.claim_id = digest(88);
        let DerivedClaimOutcome::Derived(record) =
            compose_claims(&[&parent], ClaimOperation::Retarget, Some(renamed), None)
        else {
            panic!("unchanged relay")
        };
        assert_ne!(record.claim.claim_id, digest(88));

        // A negative or limited domain is neither erased from the parent nor fabricated in the
        // child, on any axis.
        let set_axis = |claim: &mut ClaimEnvelope, axis: usize, status: DomainStatus| match axis {
            0 => claim.domains.identification = status,
            1 => claim.domains.support = status,
            _ => claim.domains.evaluated = status,
        };
        for status in [
            DomainStatus::Contradicted,
            DomainStatus::OutsideScope,
            DomainStatus::Limited,
            DomainStatus::NotClaimed,
        ] {
            for axis in 0..3 {
                let mut flagged_parent = sample_claim(1, 0.4);
                set_axis(&mut flagged_parent, axis, status);
                let mut erased = flagged_parent.clone();
                set_axis(&mut erased, axis, DomainStatus::Unknown);
                assert!(
                    matches!(
                        compose_claims(
                            &[&flagged_parent],
                            ClaimOperation::Retarget,
                            Some(erased),
                            None
                        ),
                        DerivedClaimOutcome::Refused { .. }
                    ),
                    "{status:?} on axis {axis} erased"
                );
                let clean = sample_claim(1, 0.4);
                let mut fabricated = clean.clone();
                set_axis(&mut fabricated, axis, status);
                assert!(
                    matches!(
                        compose_claims(&[&clean], ClaimOperation::Retarget, Some(fabricated), None),
                        DerivedClaimOutcome::Refused { .. }
                    ),
                    "{status:?} on axis {axis} fabricated"
                );
            }
        }

        // The legacy linear synthesis refuses an arbitrary child even when its parents align.
        let mut a = sample_claim(1, 0.4);
        let mut b = sample_claim(2, 0.4);
        a.evidence = Arc::from([Arc::from("alignment:joint_draws:shared")]);
        b.evidence = Arc::clone(&a.evidence);
        for operation in [ClaimOperation::Contrast, ClaimOperation::Aggregate] {
            assert!(
                matches!(
                    compose_claims(&[&a, &b], operation, Some(sample_claim(3, 0.4)), None),
                    DerivedClaimOutcome::Refused { .. }
                ),
                "{operation:?}"
            );
        }
    }

    #[test]
    fn retarget_weakening_is_recorded_and_domain_bound() {
        let mut parent = sample_claim(1, 0.4);
        parent.domains = ClaimDomains::new(
            DomainStatus::Identified,
            DomainStatus::Supported,
            DomainStatus::Evaluated,
        );
        let relay = |child: ClaimEnvelope| match compose_claims(
            &[&parent],
            ClaimOperation::Retarget,
            Some(child),
            None,
        ) {
            DerivedClaimOutcome::Derived(record) => record,
            other => panic!("expected relay, got {other:?}"),
        };
        let unchanged = relay(parent.clone());
        let mut weaker = parent.clone();
        weaker.domains.evaluated = DomainStatus::Unknown;
        let weakened = relay(weaker);
        assert_ne!(unchanged.claim.claim_id, weakened.claim.claim_id);
        assert!(weakened.receipt.omitted.iter().any(|field| &**field == "domains.evaluated"));
        assert!(
            weakened
                .receipt
                .unavailable_operations
                .iter()
                .any(|field| &**field == "portable_export")
        );
        let mut all_weaker = parent.clone();
        all_weaker.domains =
            ClaimDomains::new(DomainStatus::Unknown, DomainStatus::Unknown, DomainStatus::Unknown);
        let all = relay(all_weaker);
        assert_ne!(all.claim.claim_id, weakened.claim.claim_id);
        for axis in ["identification", "support", "evaluated"] {
            assert!(all.receipt.omitted.iter().any(|field| **field == format!("domains.{axis}")));
        }
    }

    #[test]
    fn lossless_receipt_alone_is_equivalent() {
        assert!(HandoffReceipt::lossless(digest(1), "host").equivalent_claim());
        let derived =
            HandoffReceipt::new(digest(1), Some(digest(2)), "host", "derive", [], [], [], []);
        assert!(!derived.equivalent_claim());
    }

    fn with_identification(
        mut claim: ClaimEnvelope,
        status: antecedent_core::identification::IdentificationStatus,
        masses: [f64; 4],
    ) -> ClaimEnvelope {
        use crate::reasoning::{IdentificationSlot, SlotAvailability};
        claim.reasoning.identification = SlotAvailability::Available(IdentificationSlot::new(
            status, masses[0], masses[1], masses[2], masses[3], true, None, false,
        ));
        claim
    }

    #[test]
    fn site_parent_premises_obligation_order_scope_and_source() {
        use crate::obligation::{
            ObligationCoordinate, ObligationKind, ObligationRecord, ObligationScope,
        };
        use crate::reasoning::{AssumptionSlot, SlotAvailability};
        use antecedent_core::assumption::{AssumptionSource, AssumptionStatus};
        let atoms = [
            (false, false, false),
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ];
        let cases: Vec<_> = (0..atoms.len())
            .flat_map(|i| (0..atoms.len()).map(move |j| vec![atoms[i], atoms[j]]))
            .collect();
        crate::identity_laws::assert_injective(&cases, Clone::clone, |keys| {
            let records: Vec<_> = keys
                .iter()
                .map(|(bound, source, check)| {
                    let scope = if *bound {
                        ObligationScope::Bound {
                            coordinate: ObligationCoordinate::derived(digest(7)),
                        }
                    } else {
                        ObligationScope::Program
                    };
                    let source = if *source {
                        AssumptionSource::Artifact
                    } else {
                        AssumptionSource::UserDeclared
                    };
                    let mut record = ObligationRecord::new(
                        "obligation",
                        scope,
                        source,
                        ObligationKind::CheckNotRun,
                        AssumptionStatus::Declared,
                        "description",
                    );
                    if *check {
                        record.required_check = Some(Arc::from("check"));
                    }
                    record
                })
                .collect();
            let mut claim = sample_claim(1, 1.0);
            claim.reasoning.assumptions = SlotAvailability::Available(AssumptionSlot::new(records));
            Some(composition_claim_premises_identity(&claim))
        });
        let mut empty = sample_claim(1, 1.0);
        empty.reasoning.assumptions = SlotAvailability::Available(AssumptionSlot::new(Vec::new()));
        let mut unavailable = empty.clone();
        unavailable.reasoning.assumptions = SlotAvailability::unavailable("not available");
        assert_ne!(
            composition_claim_premises_identity(&empty),
            composition_claim_premises_identity(&unavailable)
        );
    }

    fn associational_claim(byte: u8) -> ClaimEnvelope {
        use crate::reasoning::SlotAvailability;
        let mut claim = sample_claim(byte, 1.0);
        claim.kind = ClaimKind::Associational;
        claim.value = None;
        claim.reasoning.identification =
            SlotAvailability::unavailable(crate::reasoning::IDENTIFICATION_NOT_CLAIMED);
        claim.domains = ClaimDomains::new(
            DomainStatus::NotClaimed,
            DomainStatus::Unknown,
            DomainStatus::Evaluated,
        );
        claim
    }

    #[test]
    fn associational_kind_and_domain_have_stable_appended_names() {
        assert_eq!(ClaimKind::Associational.as_str(), "associational");
        assert_eq!(ClaimKind::from_name("associational"), Some(ClaimKind::Associational));
        assert_eq!(ClaimKind::ALL.last(), Some(&ClaimKind::Associational));
        assert_eq!(DomainStatus::NotClaimed.as_str(), "not_claimed");
        assert_eq!(DomainStatus::ALL.last(), Some(&DomainStatus::NotClaimed));
        assert!(!DomainStatus::NotClaimed.is_positive());
        assert!(!ClaimKind::Associational.is_causal());
    }

    #[test]
    fn an_association_cannot_be_retargeted_into_a_causal_claim() {
        let parent = associational_claim(1);
        let mut causal = sample_claim(2, 1.0);
        causal.reasoning.identification = parent.reasoning.identification.clone();
        assert_eq!(
            retarget_refusal(&parent, causal).as_deref(),
            Some("associational_parent_derives_causal_claim")
        );
        // Another noncausal claim over the same association is a supported derivation.
        assert_eq!(retarget_refusal(&parent, associational_claim(3)), None);
    }

    #[test]
    fn a_derivation_other_than_a_relay_asserts_nothing_its_parents_did_not() {
        use crate::reasoning::SlotAvailability;
        let departs = |parents: &[&ClaimEnvelope], derived: &ClaimEnvelope| {
            derived_departs_from_parents(parents, derived, ClaimOperation::Aggregate)
        };
        let parent = sample_claim(1, 1.0);
        assert_eq!(departs(&[&parent], &sample_claim(2, 1.0)), None);
        // A refusal carries no value, so nothing derived from it does.
        let mut refusal = parent.clone();
        refusal.kind = ClaimKind::Refusal;
        assert_eq!(departs(&[&refusal], &parent), Some("non_value_parent_derives_value_claim"));
        let mut refused_child = parent.clone();
        refused_child.kind = ClaimKind::Incomplete;
        assert_eq!(departs(&[&refusal], &refused_child), None);
        // An identification slot no parent reported is not derived.
        let mut no_slot = parent.clone();
        no_slot.reasoning.identification = SlotAvailability::unavailable("fixture");
        assert_eq!(
            departs(&[&parent, &no_slot], &sample_claim(2, 1.0)),
            Some("derived_adds_identification_slot")
        );
        // Moving between two statuses that assert nothing is still a different finding.
        let mut contradicted = parent.clone();
        contradicted.domains.support = DomainStatus::Contradicted;
        let mut limited = contradicted.clone();
        limited.domains.support = DomainStatus::Limited;
        assert_eq!(departs(&[&contradicted], &limited), Some("derived_changes_domain"));
        let mut unknown = contradicted.clone();
        unknown.domains.support = DomainStatus::Unknown;
        assert_eq!(departs(&[&contradicted], &unknown), None);
        // A relay keeps its own reasons for these changes.
        assert_eq!(
            derived_departs_from_parents(&[&contradicted], &limited, ClaimOperation::Retarget),
            None
        );
    }

    fn retarget_refusal(parent: &ClaimEnvelope, child: ClaimEnvelope) -> Option<String> {
        match compose_claims(&[parent], ClaimOperation::Retarget, Some(child), None) {
            DerivedClaimOutcome::Refused { restriction, .. } => Some(restriction.to_string()),
            DerivedClaimOutcome::Derived(_) => None,
            other => panic!("unexpected outcome {other:?}"),
        }
    }

    #[test]
    fn withdrawal_is_known_without_a_current_snapshot() {
        let claim = sample_claim(1, 0.4);
        let snapshot = claim.identities.data_snapshot;
        let offline_withdrawn = ClaimFreshness::of(&claim, Some(snapshot), None, None, true, true);
        assert!(offline_withdrawn.historically_valid);
        assert_eq!(offline_withdrawn.currently_applicable, Some(false));
        assert!(offline_withdrawn.withdrawn);
        assert!(offline_withdrawn.locally_ready);
        let offline_superseded =
            ClaimFreshness::of(&claim, Some(snapshot), None, Some(digest(99)), false, true);
        assert!(offline_superseded.historically_valid);
        assert_eq!(offline_superseded.currently_applicable, Some(false));
        assert_eq!(offline_superseded.superseded_by, Some(digest(99)));
        // Not withdrawn and offline: applicability really is unknown.
        let offline = ClaimFreshness::of(&claim, Some(snapshot), None, None, false, true);
        assert!(offline.historically_valid);
        assert_eq!(offline.currently_applicable, None);
        assert!(offline.locally_ready);
        // A matching snapshot does not override withdrawal or supersession.
        let withdrawn_here =
            ClaimFreshness::of(&claim, Some(snapshot), Some(snapshot), None, true, true);
        assert_eq!(withdrawn_here.currently_applicable, Some(false));
        let superseded_here = ClaimFreshness::of(
            &claim,
            Some(snapshot),
            Some(snapshot),
            Some(digest(99)),
            false,
            true,
        );
        assert_eq!(superseded_here.currently_applicable, Some(false));
        // Online and matching snapshot: applicable; mismatching: not.
        // Local readiness is copied and does not decide applicability.
        let current =
            ClaimFreshness::of(&claim, Some(snapshot), Some(snapshot), None, false, false);
        assert_eq!(current.currently_applicable, Some(true));
        assert!(!current.locally_ready);
        assert!(current.historically_valid);
        assert_eq!(
            ClaimFreshness::of(&claim, Some(snapshot), Some(digest(77)), None, false, true)
                .currently_applicable,
            Some(false)
        );
    }

    #[test]
    fn nan_identified_mass_cannot_pass_the_strengthening_gate() {
        use antecedent_core::identification::IdentificationStatus::NonparametricallyIdentified as Np;
        let parent = sample_claim(1, 0.4);
        let nan_child = with_identification(sample_claim(3, 0.4), Np, [f64::NAN, 0.6, 0.0, 0.0]);
        assert_eq!(
            retarget_refusal(&parent, nan_child.clone()).as_deref(),
            Some("identification_masses_invalid")
        );
        // A NaN parent mass no longer disables the comparison for that parent.
        let nan_parent = with_identification(sample_claim(1, 0.4), Np, [f64::NAN, 0.6, 0.0, 0.0]);
        assert_eq!(
            retarget_refusal(&nan_parent, sample_claim(3, 0.4)).as_deref(),
            Some("identification_masses_invalid")
        );
        // Masses that are finite but do not partition unit mass are malformed too.
        let inflated = with_identification(sample_claim(3, 0.4), Np, [0.4, 0.6, 0.5, 0.0]);
        assert_eq!(
            retarget_refusal(&parent, inflated.clone()).as_deref(),
            Some("identification_masses_invalid")
        );
        assert_eq!(
            identification_strengthened(&[&parent], &nan_child),
            Some("identification_masses_invalid")
        );
        assert_eq!(
            identification_strengthened(&[&nan_parent], &parent),
            Some("identification_masses_invalid")
        );
        assert_eq!(
            identification_strengthened(&[&parent], &inflated),
            Some("identification_masses_invalid")
        );
        let slack = crate::reasoning::IDENTIFICATION_MONOTONE_SLACK;
        let mass = |identified: f64| {
            with_identification(
                sample_claim(3, identified),
                Np,
                [identified, 1.0 - identified, 0.0, 0.0],
            )
        };
        let base = mass(0.25);
        assert_eq!(identification_strengthened(&[&base], &mass(0.25 + slack)), None);
        assert_eq!(
            identification_strengthened(&[&base], &mass(0.25 + slack + slack)),
            Some("parents_not_retroactively_strengthened")
        );
        let renorm = |identified: f64| {
            let scale = 3.0;
            let identified = identified * scale;
            let rest = (1.0 - identified / scale) * scale;
            identified / (identified + rest)
        };
        let scaled = mass(renorm(0.25));
        assert_eq!(identification_strengthened(&[&scaled], &mass(renorm(0.25 + slack))), None);
        assert_eq!(
            identification_strengthened(&[&scaled], &mass(renorm(0.25 + slack + slack))),
            Some("parents_not_retroactively_strengthened")
        );
        let unnormalized = with_identification(sample_claim(4, 0.5), Np, [1.5, 1.5, 0.0, 0.0]);
        assert_eq!(
            identification_strengthened(&[&base], &unnormalized),
            Some("identification_masses_invalid")
        );
    }

    #[test]
    fn derived_status_cannot_be_stronger_than_the_weakest_parent() {
        use antecedent_core::identification::IdentificationStatus::{
            NonparametricallyIdentified as Np, NotIdentified as No, PartiallyIdentified as Pi,
        };
        let parent = with_identification(sample_claim(1, 0.0), No, [0.0, 1.0, 0.0, 0.0]);
        let child = with_identification(sample_claim(3, 0.0), Np, [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(
            retarget_refusal(&parent, child.clone()).as_deref(),
            Some("derived_strengthens_identification_status")
        );
        let weaker = with_identification(sample_claim(3, 0.0), No, [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(retarget_refusal(&parent, weaker.clone()), None);
        let partial_parent = with_identification(sample_claim(1, 0.4), Pi, [0.4, 0.6, 0.0, 0.0]);
        let np_child = with_identification(sample_claim(3, 0.4), Np, [0.4, 0.6, 0.0, 0.0]);
        assert_eq!(
            retarget_refusal(&partial_parent, np_child.clone()).as_deref(),
            Some("derived_strengthens_identification_status")
        );
        assert_eq!(
            identification_strengthened(&[&parent], &child),
            Some("derived_strengthens_identification_status")
        );
        assert_eq!(identification_strengthened(&[&parent], &weaker), None);
        assert_eq!(
            identification_strengthened(&[&partial_parent], &np_child),
            Some("derived_strengthens_identification_status")
        );
        assert_eq!(identification_strengthened(&[&np_child], &partial_parent), None);
        let strong = with_identification(sample_claim(2, 0.8), Np, [0.8, 0.2, 0.0, 0.0]);
        let middle = with_identification(sample_claim(3, 0.5), Np, [0.5, 0.5, 0.0, 0.0]);
        assert_eq!(
            identification_strengthened(&[&parent, &strong], &middle),
            Some("parents_not_retroactively_strengthened")
        );
    }

    #[test]
    fn identification_slot_try_new_requires_a_probability_partition() {
        use crate::reasoning::IdentificationSlot;
        use antecedent_core::identification::IdentificationStatus::NonparametricallyIdentified as Np;
        let build = |m: [f64; 4]| {
            IdentificationSlot::try_new(Np, m[0], m[1], m[2], m[3], true, None, false)
        };
        assert!(build([0.25, 0.25, 0.25, 0.25]).is_ok());
        assert_eq!(build([f64::NAN, 0.0, 0.0, 1.0]).err(), Some("identification_mass_not_finite"));
        assert_eq!(build([1.5, -0.5, 0.0, 0.0]).err(), Some("identification_mass_out_of_range"));
        assert_eq!(build([0.5, 0.2, 0.0, 0.0]).err(), Some("identification_mass_not_partition"));
    }

    fn aligned_claim(byte: u8, snapshot: u8, evidence: &str) -> ClaimEnvelope {
        let mut claim = sample_claim(byte, 0.4);
        claim.identities.data_snapshot = digest(snapshot);
        claim.evidence = Arc::from([Arc::from(evidence)]);
        claim
    }

    #[test]
    fn contrast_alignment_requires_the_same_draw_set_and_snapshot() {
        let contrast = |left: &ClaimEnvelope, right: &ClaimEnvelope| {
            claim_compatibility(&[left, right], ClaimOperation::Contrast, None)
        };
        let a = aligned_claim(1, 16, "alignment:replicate_ids:aa11");
        let same = aligned_claim(2, 16, "alignment:replicate_ids:aa11");
        assert!(contrast(&a, &same).compatible);
        // Same mechanism, different replicate set.
        let other_draws = aligned_claim(2, 16, "alignment:replicate_ids:bb22");
        let report = contrast(&a, &other_draws);
        assert!(!report.compatible);
        assert!(report.unresolved.iter().any(|item| &**item == "alignment"));
        // Same declared draw set id on a different data snapshot is not one draw set.
        let other_snapshot = aligned_claim(2, 17, "alignment:replicate_ids:aa11");
        assert!(!contrast(&a, &other_snapshot).compatible);
        // A bare kind names no draw set at all.
        let bare_a = aligned_claim(1, 16, "replicate_ids");
        let bare_b = aligned_claim(2, 16, "replicate_ids");
        assert!(!contrast(&bare_a, &bare_b).compatible);
        // Different kinds do not align either.
        let joint = aligned_claim(2, 16, "alignment:joint_draws:aa11");
        assert!(!contrast(&a, &joint).compatible);
    }

    #[test]
    fn chained_receipt_keeps_earlier_operation_and_retention_losses() {
        let id = digest(1);
        let chained =
            HandoffReceipt::lossy_scalar(id, "a").chain(&HandoffReceipt::lossless(id, "b"));
        for operation in ["accept_as_claim", "re_estimate"] {
            assert!(
                chained.unavailable_operations.iter().any(|op| &**op == operation),
                "{operation} must stay unavailable"
            );
        }
        for lost in ["reasoning", "domains", "identities"] {
            assert!(chained.omitted.iter().any(|f| &**f == lost));
            assert!(
                !chained.retained.iter().any(|f| &**f == lost),
                "{lost} is omitted and cannot also be retained"
            );
        }
        assert!(!chained.retained.iter().any(|f| &**f == "claim.envelope"));
        assert!(!chained.equivalent_claim());
        assert!(chained.unresolved.is_empty());
    }

    #[test]
    fn incomplete_retention_cannot_be_recovered_by_a_later_hop() {
        let id = digest(1);
        let first =
            HandoffReceipt::new(id, Some(id), "a", "partial", [Arc::from("value")], [], [], []);
        assert!(!first.equivalent_claim());
        let next = HandoffReceipt::new(
            id,
            Some(id),
            "b",
            "forward",
            [Arc::from("value"), Arc::from("claim.envelope")],
            [],
            [],
            [],
        );
        let chained = first.chain(&next);
        assert_eq!(&*chained.retained, &[Arc::<str>::from("value")]);
        assert!(!chained.equivalent_claim());
        assert!(
            HandoffReceipt::lossless(id, "a")
                .chain(&HandoffReceipt::lossless(id, "b"))
                .equivalent_claim()
        );
    }

    #[test]
    fn complete_forwarding_preserves_scalar_retention_in_either_order() {
        let id = digest(1);
        let scalar = HandoffReceipt::lossy_scalar(id, "scalar");
        let complete = HandoffReceipt::lossless(id, "complete");
        for chained in [complete.chain(&scalar), scalar.chain(&complete)] {
            assert_eq!(chained.retained, scalar.retained);
            assert_eq!(chained.omitted, scalar.omitted);
            assert_eq!(chained.unavailable_operations, scalar.unavailable_operations);
            assert!(!chained.equivalent_claim());
        }
        // Naming the same output without naming the retained semantics is not
        // evidence that all four required sections survived.
        let empty = HandoffReceipt::new(id, Some(id), "empty", "unspecified", [], [], [], []);
        assert!(!empty.equivalent_claim());
        assert!(empty.chain(&complete).retained.is_empty());
    }

    #[test]
    fn chaining_receipts_of_different_claims_is_a_discontinuity() {
        let first = HandoffReceipt::lossless(digest(1), "a");
        let second = HandoffReceipt::lossless(digest(2), "b");
        let chained = first.chain(&second);
        assert!(chained.unresolved.iter().any(|item| &**item == "chain_discontinuity"));
        assert!(chained.retained.is_empty());
        assert!(!chained.equivalent_claim());
        for (a, b) in [
            (first.clone(), HandoffReceipt::lossy_scalar(digest(2), "b")),
            (HandoffReceipt::lossy_scalar(digest(1), "a"), second.clone()),
        ] {
            let broken = a.chain(&b);
            assert!(broken.retained.is_empty());
            assert!(broken.unresolved.iter().any(|item| &**item == "chain_discontinuity"));
            assert!(!broken.equivalent_claim());
        }
        // A contiguous chain of lossless hops stays equivalent.
        assert!(first.chain(&HandoffReceipt::lossless(digest(1), "c")).equivalent_claim());
    }

    #[test]
    fn claim_quotation_is_single_pass_and_bounds_even_empty_parent_records() {
        let mut claim = sample_claim(1, 1.0);
        claim.evidence = Arc::from([]);
        let mut limits = CheckedWorldPointLimits {
            max_target_work: 4096,
            max_target_payload_bytes: 4096,
            max_target_depth: 64,
            max_memory_bytes: 0,
            max_terms: 2,
            max_comparisons: 4,
            max_world_actions: 0,
            max_assumption_records: 0,
            max_evidence_references: 0,
            max_evidence_bytes: 0,
        };
        let ctx = antecedent_core::ExecutionContext::for_tests(17);
        // FromFn is one-shot; quotation cannot replay or clone this iterator.
        let calls = std::cell::Cell::new(0);
        let single = std::iter::from_fn(|| {
            calls.set(calls.get() + 1);
            (calls.get() == 1).then_some(&claim)
        });
        let quoted = quote_claim_premises(single, 1, &limits, &ctx).unwrap();
        assert!(quoted.work >= 64);
        assert_eq!(calls.get(), 2);
        calls.set(0);
        let endless = std::iter::from_fn(|| {
            calls.set(calls.get() + 1);
            Some(&claim)
        });
        assert_eq!(
            quote_claim_premises(endless, 1, &limits, &ctx).unwrap_err(),
            CheckedWorldPointError::TermLimit
        );
        assert_eq!(calls.get(), 2);
        limits.max_target_work = 1;
        assert_eq!(
            quote_claim_premises(std::iter::once(&claim), 1, &limits, &ctx).unwrap_err(),
            CheckedWorldPointError::TermLimit
        );
        ctx.cancellation.cancel();
        assert_eq!(
            quote_claim_premises(std::iter::empty(), 0, &limits, &ctx).unwrap_err(),
            CheckedWorldPointError::Cancelled
        );
    }

    #[test]
    fn a_new_envelope_claims_no_calibration_or_attestation() {
        // Whatever kind and domains the producer states, a new envelope is calibrated by
        // nothing and attested by nothing: both are set only by a later projection.
        let claim = sample_claim(1, 1.0);
        let built = ClaimEnvelope::new(
            claim.claim_id,
            claim.identities,
            ClaimKind::Point,
            Some(1.0),
            None,
            claim.reasoning.clone(),
            ClaimDomains::new(
                DomainStatus::Identified,
                DomainStatus::Supported,
                DomainStatus::Evaluated,
            ),
            claim.execution,
            claim.evidence.clone(),
        );
        let expected = CalibrationView::default();
        assert_eq!(built.calibration, expected);
        assert_eq!(&*built.calibration.status, "not_measured");
        assert_eq!(
            built.calibration.reason.as_deref(),
            Some(antecedent_core::reason_code!("not_executed"))
        );
        assert!(built.calibration.record_id.is_none());
        assert!(built.attested.is_empty());
        assert_eq!(built.kind, ClaimKind::Point);
        assert_eq!(built.domains.identification, DomainStatus::Identified);
        assert_eq!(built.domains.support, DomainStatus::Supported);
        assert_eq!(built.domains.evaluated, DomainStatus::Evaluated);
        assert_ne!(built.calibration.status.as_ref(), "calibrated");
        let associational = ClaimEnvelope::new(
            digest(2),
            claim.identities,
            ClaimKind::Associational,
            Some(1.0),
            None,
            claim.reasoning,
            ClaimDomains::new(
                DomainStatus::NotClaimed,
                DomainStatus::Unknown,
                DomainStatus::Evaluated,
            ),
            None,
            claim.evidence,
        );
        assert_eq!(associational.kind, ClaimKind::Associational);
        assert_eq!(associational.calibration, expected);
        assert_eq!(associational.domains.identification, DomainStatus::NotClaimed);
        assert!(associational.attested.is_empty());
    }

    fn sample_claim(byte: u8, identified_mass: f64) -> ClaimEnvelope {
        use crate::reasoning::{
            AssumptionSlot, IdentificationSlot, ReasoningView, SlotAvailability, SupportSlot,
            UncertaintySlot,
        };
        use antecedent_core::identification::IdentificationStatus;
        ClaimEnvelope::new(
            digest(byte),
            ContractIdentities::new(
                digest(10),
                digest(11),
                Some(digest(12)),
                Some(digest(13)),
                digest(14),
                digest(15),
                digest(16),
            ),
            ClaimKind::Point,
            Some(0.0),
            None,
            ReasoningView::new(
                SlotAvailability::Available(IdentificationSlot::new(
                    IdentificationStatus::NonparametricallyIdentified,
                    identified_mass,
                    1.0 - identified_mass,
                    0.0,
                    0.0,
                    true,
                    None,
                    false,
                )),
                SlotAvailability::Available(SupportSlot::new(
                    "supported",
                    None,
                    SlotAvailability::unavailable("not_evaluated"),
                )),
                SlotAvailability::Available(UncertaintySlot::new([])),
                SlotAvailability::Available(AssumptionSlot::new([])),
            ),
            ClaimDomains::new(
                DomainStatus::Identified,
                DomainStatus::Unknown,
                DomainStatus::Evaluated,
            ),
            Some(digest(20)),
            [Arc::from("snapshot:test")],
        )
    }

    #[test]
    fn a_new_envelope_never_starts_calibrated_whatever_kind_and_domains_it_states() {
        let expected = CalibrationView::default();
        assert_eq!(&*expected.status, "not_measured");
        assert_eq!(expected.reason.as_deref(), Some(antecedent_core::reason_code!("not_executed")));
        assert!(expected.interval_counts.is_none());
        assert!(expected.record_id.is_none());
        assert!(expected.scope_n.is_none());
        assert!(expected.scope_n_max.is_none());
        assert!(expected.scope_dependence.is_none());
        assert!(expected.calibration_sha.is_none());
        assert!(expected.nominal.is_none());
        assert!(expected.observed.is_none());
        assert!(expected.basis.is_none());
        assert!(expected.secondary.is_empty());
        for kind in ClaimKind::ALL {
            for identification in
                [DomainStatus::Identified, DomainStatus::NotClaimed, DomainStatus::Unknown]
            {
                let claim = sample_claim(1, 0.4);
                let built = ClaimEnvelope::new(
                    claim.claim_id,
                    claim.identities,
                    kind,
                    claim.value,
                    claim.outcome_units.clone(),
                    claim.reasoning.clone(),
                    ClaimDomains::new(
                        identification,
                        DomainStatus::Supported,
                        DomainStatus::Evaluated,
                    ),
                    claim.execution,
                    claim.evidence.clone(),
                );
                assert_eq!(built.calibration, expected, "{kind:?} {identification:?}");
                assert!(built.attested.is_empty(), "{kind:?}");
                assert_eq!(built.kind, kind);
                assert_eq!(built.domains.identification, identification);
                assert_ne!(built.calibration.status.as_ref(), "calibrated");
            }
        }
    }

    #[test]
    fn lossless_and_lossy_receipts_state_retention_and_do_not_restore_it() {
        let id = digest(1);
        let lossless = HandoffReceipt::lossless(id, "host");
        assert_eq!(lossless.output, Some(id));
        assert!(lossless.omitted.is_empty());
        assert!(lossless.unresolved.is_empty());
        assert!(lossless.unavailable_operations.is_empty());
        for required in ["claim.envelope", "identities", "reasoning", "domains"] {
            assert!(lossless.retained.iter().any(|field| &**field == required), "{required}");
        }
        assert!(lossless.equivalent_claim());
        let mut dropped = lossless.clone();
        dropped.retained = Arc::from(
            lossless
                .retained
                .iter()
                .filter(|field| field.as_ref() != "domains")
                .cloned()
                .collect::<Vec<_>>(),
        );
        assert!(!dropped.equivalent_claim(), "dropping domains is not a lossless claim");

        let lossy = HandoffReceipt::lossy_scalar(id, "restricted");
        assert_eq!(
            lossy.retained.iter().map(AsRef::as_ref).collect::<Vec<_>>(),
            ["value", "claim.id"]
        );
        for omitted in ["unidentified_mass", "reasoning", "domains", "identities"] {
            assert!(lossy.omitted.iter().any(|field| &**field == omitted), "{omitted}");
        }
        for blocked in ["accept_as_claim", "re_estimate"] {
            assert!(
                lossy.unavailable_operations.iter().any(|field| &**field == blocked),
                "{blocked}"
            );
        }
        assert!(!lossy.equivalent_claim());
        let restored = lossy.chain(&HandoffReceipt::lossless(id, "later"));
        for omitted in ["reasoning", "domains", "identities"] {
            assert!(restored.omitted.iter().any(|field| &**field == omitted), "{omitted} restored");
            assert!(!restored.retained.iter().any(|field| &**field == omitted));
        }
        for blocked in ["accept_as_claim", "re_estimate"] {
            assert!(restored.unavailable_operations.iter().any(|field| &**field == blocked));
        }
        assert!(!restored.equivalent_claim());
    }

    #[test]
    fn freshness_records_withdrawal_even_when_the_snapshot_still_matches() {
        let claim = sample_claim(1, 0.4);
        let snapshot = claim.identities.data_snapshot;
        let cases = [
            (false, false, None, None, true),
            (false, false, Some(true), Some(snapshot), true),
            (false, false, Some(false), Some(digest(77)), false),
            (true, false, Some(false), Some(snapshot), true),
            (true, false, Some(false), None, false),
            (false, true, Some(false), Some(snapshot), true),
            (true, true, Some(false), Some(snapshot), false),
        ];
        for (withdrawn, superseded, applicable, current, locally_ready) in cases {
            let superseded_by = superseded.then(|| digest(99));
            let freshness = ClaimFreshness::of(
                &claim,
                Some(snapshot),
                current,
                superseded_by,
                withdrawn,
                locally_ready,
            );
            assert!(freshness.historically_valid);
            assert_eq!(freshness.currently_applicable, applicable, "{withdrawn} {superseded}");
            assert_eq!(freshness.withdrawn, withdrawn);
            assert_eq!(freshness.superseded_by, superseded_by);
            assert_eq!(freshness.locally_ready, locally_ready);
            assert_eq!(freshness.as_of_snapshot, Some(snapshot));
        }
    }

    #[test]
    fn compatibility_refuses_a_missing_parent_a_pool_and_an_unaligned_contrast() {
        let left = sample_claim(1, 0.4);
        let right = sample_claim(2, 0.4);
        let empty = claim_compatibility(&[], ClaimOperation::Compare, None);
        assert!(!empty.compatible);
        assert_eq!(empty.restriction.as_deref(), Some("need_parent_claims"));
        let one = claim_compatibility(&[&left], ClaimOperation::Compare, None);
        assert!(!one.compatible);
        assert_eq!(one.restriction.as_deref(), Some("need_two_claims"));
        let retarget = claim_compatibility(&[&left], ClaimOperation::Retarget, None);
        assert!(retarget.compatible, "one parent with a shared product can be retargeted");
        let mut no_product = left.clone();
        no_product.identities.identification_product = None;
        let refused_retarget = claim_compatibility(&[&no_product], ClaimOperation::Retarget, None);
        assert!(!refused_retarget.compatible);
        assert_eq!(
            refused_retarget.restriction.as_deref(),
            Some("retarget_requires_shared_product")
        );
        let pool =
            claim_compatibility(&[&left, &right], ClaimOperation::Pool, Some("joint_draws:shared"));
        assert!(!pool.compatible);
        assert_eq!(pool.restriction.as_deref(), Some("unsupported_synthesis"));
        assert!(pool.unresolved.iter().any(|item| &**item == "transport"));
        let compare = claim_compatibility(&[&left, &right], ClaimOperation::Compare, None);
        assert!(compare.compatible);
        let mut other_observation = right.clone();
        other_observation.identities.observation = digest(90);
        let observation =
            claim_compatibility(&[&left, &other_observation], ClaimOperation::Compare, None);
        assert!(!observation.compatible);
        assert!(observation.unresolved.iter().any(|item| &**item == "observation"));
        let mut other_units = right.clone();
        other_units.outcome_units = Some(Arc::from("mmol"));
        let units = claim_compatibility(&[&left, &other_units], ClaimOperation::Aggregate, None);
        assert!(!units.compatible);
        assert!(units.unresolved.iter().any(|item| &**item == "outcome_units"));
        let aligned = aligned_claim(1, 16, "alignment:joint_draws:shared");
        let same = aligned_claim(2, 16, "alignment:joint_draws:shared");
        assert!(claim_compatibility(&[&aligned, &same], ClaimOperation::Contrast, None).compatible);
        assert!(
            claim_compatibility(&[&aligned, &same], ClaimOperation::Aggregate, None).compatible
        );
        let other = aligned_claim(2, 16, "alignment:joint_draws:other");
        assert!(
            !claim_compatibility(&[&aligned, &other], ClaimOperation::Contrast, None).compatible
        );
    }

    #[test]
    fn identified_mass_keeps_the_monotone_slack_and_refuses_a_crossing() {
        use antecedent_core::identification::IdentificationStatus::{
            NonparametricallyIdentified as Np, NotIdentified as No, PartiallyIdentified as Pi,
        };
        let slack = crate::reasoning::IDENTIFICATION_MONOTONE_SLACK;
        let slot = |status, identified: f64| {
            with_identification(
                sample_claim(1, identified),
                status,
                [identified, 1.0 - identified, 0.0, 0.0],
            )
        };
        let parent = slot(Np, 0.25);
        let within = slot(Np, 0.25 + slack);
        let past = slot(Np, 0.25 + slack + slack);
        assert_eq!(identification_strengthened(&[&parent], &within), None);
        assert_eq!(
            identification_strengthened(&[&parent], &past),
            Some("parents_not_retroactively_strengthened")
        );
        // A common scale of a unit partition, renormalized, keeps the same decision.
        let renorm = |identified: f64, scale: f64| {
            let masses = [identified * scale, (1.0 - identified) * scale, 0.0, 0.0];
            let sum = masses.iter().sum::<f64>();
            masses.map(|mass| mass / sum)[0]
        };
        let scaled_parent = slot(Np, renorm(0.25, 3.0));
        let scaled_within = slot(Np, renorm(0.25 + slack, 3.0));
        let scaled_past = slot(Np, renorm(0.25 + slack + slack, 3.0));
        assert_eq!(identification_strengthened(&[&scaled_parent], &scaled_within), None);
        assert_eq!(
            identification_strengthened(&[&scaled_parent], &scaled_past),
            Some("parents_not_retroactively_strengthened")
        );
        // An unnormalized scale is not a probability partition.
        let inflated = with_identification(sample_claim(3, 0.5), Np, [0.5, 1.5, 0.0, 0.0]);
        assert_eq!(
            identification_strengthened(&[&parent], &inflated),
            Some("identification_masses_invalid")
        );
        let nan = with_identification(sample_claim(3, 0.25), Np, [f64::NAN, 0.75, 0.0, 0.0]);
        assert_eq!(
            identification_strengthened(&[&parent], &nan),
            Some("identification_masses_invalid")
        );
        let weak = slot(No, 0.0);
        let raised = slot(Pi, 0.0);
        assert_eq!(
            identification_strengthened(&[&weak], &raised),
            Some("derived_strengthens_identification_status")
        );
        assert_eq!(identification_strengthened(&[&raised], &weak), None);
        let strong = slot(Np, 0.8);
        let middle = slot(Np, 0.5);
        assert_eq!(
            identification_strengthened(&[&weak, &strong], &middle),
            Some("parents_not_retroactively_strengthened")
        );
        let mut dropped = parent.clone();
        dropped.reasoning.identification =
            crate::reasoning::SlotAvailability::unavailable("dropped");
        assert_eq!(
            identification_strengthened(&[&parent], &dropped),
            Some("derived_drops_identification_slot")
        );
        assert_eq!(
            derived_departs_from_parents(&[&parent], &past, ClaimOperation::Aggregate),
            Some("parents_not_retroactively_strengthened")
        );
        assert_eq!(
            derived_departs_from_parents(&[&parent], &within, ClaimOperation::Aggregate),
            None
        );
    }

    fn open_obligation(
        id: &str,
        scope: crate::obligation::ObligationScope,
    ) -> crate::obligation::ObligationRecord {
        use antecedent_core::assumption::{AssumptionSource, AssumptionStatus};
        crate::obligation::ObligationRecord::new(
            id,
            scope,
            AssumptionSource::UserDeclared,
            crate::obligation::ObligationKind::CheckNotRun,
            AssumptionStatus::Declared,
            "an open premise",
        )
    }

    fn with_assumptions(
        mut claim: ClaimEnvelope,
        records: Option<Vec<crate::obligation::ObligationRecord>>,
    ) -> ClaimEnvelope {
        use crate::reasoning::{AssumptionSlot, SlotAvailability};
        claim.reasoning.assumptions = match records {
            Some(records) => SlotAvailability::Available(AssumptionSlot::new(records)),
            None => SlotAvailability::unavailable("not_read"),
        };
        claim
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn a_derived_claim_is_refused_standing_stronger_than_any_parent_on_every_facet() {
        use crate::obligation::ObligationScope;
        use antecedent_core::identification::IdentificationStatus::{
            NonparametricallyIdentified as Np, NotIdentified as No, PartiallyIdentified as Pi,
        };
        let parent = sample_claim(1, 0.4);
        let derived = |edit: &dyn Fn(&mut ClaimEnvelope)| -> ClaimEnvelope {
            let mut child = sample_claim(2, 0.4);
            edit(&mut child);
            child
        };
        // Equal and weaker standing is never refused here.
        assert_eq!(derived_exceeds_parents(&[&parent], &derived(&|_| {})), None);
        let weaker = derived(&|child: &mut ClaimEnvelope| {
            child.domains = ClaimDomains::new(
                DomainStatus::Unknown,
                DomainStatus::Unknown,
                DomainStatus::Unknown,
            );
            child.reasoning.identification =
                crate::reasoning::SlotAvailability::unavailable("none");
        });
        assert_eq!(derived_exceeds_parents(&[&parent], &weaker), None);

        // Each domain axis: a positive status the parent did not hold is an upgrade.
        for (axis, status) in [
            (ClaimDomainAxis::Identification, DomainStatus::Supported),
            (ClaimDomainAxis::Support, DomainStatus::Supported),
            (ClaimDomainAxis::Evaluated, DomainStatus::Identified),
        ] {
            let upgraded = derived(&|child: &mut ClaimEnvelope| match axis {
                ClaimDomainAxis::Identification => child.domains.identification = status,
                ClaimDomainAxis::Support => child.domains.support = status,
                ClaimDomainAxis::Evaluated => child.domains.evaluated = status,
            });
            assert_eq!(
                derived_exceeds_parents(&[&parent], &upgraded),
                Some("derived_upgrades_domain"),
                "{axis:?}"
            );
        }

        // Identification: a larger identified mass and a stronger status are each refused.
        let more_mass = with_identification(sample_claim(2, 0.4), Np, [0.9, 0.1, 0.0, 0.0]);
        assert_eq!(
            derived_exceeds_parents(&[&parent], &more_mass),
            Some("parents_not_retroactively_strengthened")
        );
        let weak_parent = with_identification(sample_claim(1, 0.0), Pi, [0.0, 1.0, 0.0, 0.0]);
        let stronger = with_identification(sample_claim(2, 0.0), Np, [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(
            derived_exceeds_parents(&[&weak_parent], &stronger),
            Some("derived_strengthens_identification_status")
        );
        // The weakest parent bounds the derived status, whatever order the parents come in.
        let none = with_identification(sample_claim(3, 0.0), No, [0.0, 1.0, 0.0, 0.0]);
        for parents in [[&parent, &none], [&none, &parent]] {
            assert_eq!(
                derived_exceeds_parents(&parents, &stronger),
                Some("derived_strengthens_identification_status")
            );
        }
        // A derived claim reporting a slot no parent reported adds identification.
        let mut slotless = sample_claim(1, 0.0);
        slotless.reasoning.identification = crate::reasoning::SlotAvailability::unavailable("none");
        assert_eq!(
            derived_exceeds_parents(&[&slotless], &sample_claim(2, 0.0)),
            Some("derived_adds_identification_slot")
        );

        // Kind: an association never derives a causal claim.
        assert_eq!(
            derived_exceeds_parents(&[&associational_claim(4)], &sample_claim(5, 1.0)),
            Some("associational_parent_derives_causal_claim")
        );

        // Calibration: calibrated only when every parent is.
        let calibrated =
            |child: &mut ClaimEnvelope| child.calibration.status = Arc::from("calibrated");
        let mut calibrated_parent = parent.clone();
        calibrated(&mut calibrated_parent);
        assert_eq!(
            derived_exceeds_parents(&[&parent], &derived(&calibrated)),
            Some("derived_upgrades_calibration")
        );
        assert_eq!(
            derived_exceeds_parents(&[&calibrated_parent, &parent], &derived(&calibrated)),
            Some("derived_upgrades_calibration")
        );
        assert_eq!(derived_exceeds_parents(&[&calibrated_parent], &derived(&calibrated)), None);

        // Obligations: an open obligation of any parent survives, by id and under a new scope.
        let holder = with_assumptions(
            sample_claim(1, 0.4),
            Some(vec![open_obligation("premise_a", ObligationScope::Program)]),
        );
        let rebound = with_assumptions(
            sample_claim(2, 0.4),
            Some(vec![open_obligation("premise_a", ObligationScope::Factor)]),
        );
        assert_eq!(derived_exceeds_parents(&[&holder, &parent], &rebound), None);
        let emptied = with_assumptions(sample_claim(2, 0.4), Some(Vec::new()));
        assert_eq!(
            derived_exceeds_parents(&[&holder, &parent], &emptied),
            Some("derived_drops_parent_obligation")
        );
        let other = with_assumptions(
            sample_claim(2, 0.4),
            Some(vec![open_obligation("premise_b", ObligationScope::Program)]),
        );
        assert_eq!(
            derived_exceeds_parents(&[&holder], &other),
            Some("derived_drops_parent_obligation")
        );
        // An unreadable slot is owed an obligation that stands for it, never read as none.
        let unreadable = with_assumptions(sample_claim(1, 0.4), None);
        assert_eq!(
            derived_exceeds_parents(&[&unreadable], &emptied),
            Some("derived_drops_parent_obligation")
        );
        let stand_in = with_assumptions(
            sample_claim(2, 0.4),
            Some(vec![open_obligation("slot_unreadable", ObligationScope::Program)]),
        );
        assert_eq!(derived_exceeds_parents(&[&unreadable], &stand_in), None);
        assert_eq!(derived_exceeds_parents(&[&unreadable], &unreadable.clone()), None);
        // A derived claim that states no assumptions loses the open obligations parents hold.
        assert_eq!(
            derived_exceeds_parents(&[&holder], &unreadable),
            Some("derived_drops_parent_obligation")
        );
    }
}
