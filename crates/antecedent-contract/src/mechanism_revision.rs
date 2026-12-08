//! Versioned mechanisms: a revision lifecycle with typed classification, identification
//! reuse, evidence memberships and claim revalidation.
//!
//! A mechanism of [`crate::mechanism_composition`] is one fitted conditional law. Here a
//! mechanism is a *versioned scientific object* in a [`MechanismLineage`]: it can be
//! introduced, refitted, specialized to a context, given an alternative, merged,
//! superseded and retired. Nothing is mutated in place; every revision is a new version
//! with a content identity ([`MechanismVersionId`]) bound to its declaration, its parent
//! versions and the operation that produced it.
//!
//! The module is the rules layer only. It computes no statistic. It decides:
//!
//! * what a revision *is* ([`classify_revision`]): a statistical realization under the
//!   same coordinate, or a change of intervention, context, population, horizon or
//!   structure, and the [`crate::TransformEffect`]s that follow;
//! * whether an identification derivation may be reused
//!   ([`check_identification_reuse`]): only while the target identity and the mechanism
//!   premises (invariance and selection admissions, mechanism contexts and parent sets)
//!   are unchanged; otherwise a typed [`IdentificationObligation`] names what must be
//!   re-identified;
//! * whether the evidence roles of a revision are admissible ([`check_memberships`]):
//!   validation evidence never overlaps fit, selection or proposal evidence, and a
//!   declared reuse among the others is recorded and surfaced;
//! * whether a parent and its contextual specializations may be partially pooled
//!   ([`check_pooling_admission`]): the ledger must admit the combination and the
//!   exchangeability must be declared;
//! * which revisions a discovered structure proposes ([`propose_revisions`]): candidates with an
//!   identity and no standing, never versions, and which evidence of earlier steps a later
//!   validation may not reuse ([`check_lineage_memberships`]);
//! * which dependent claims stay valid, must be recomputed or are withdrawn when a
//!   lineage changes ([`revalidate_mechanism_revision`]), through the claim graph of
//!   [`crate::composition_verification`], whose rules are not changed here.
//!
//! Unresolved issues (open identification, confounding, an unsupported specialization,
//! an evidence overlap, an incompatible joint law) stay visible as typed
//! [`UnresolvedRevisionIssue`] entries of a [`RevisionOutcome`]; none is dropped or
//! converted into a default.
//!
//! The lineage identity binds only *model-conditional* routes
//! ([`MechanismLineage::lineage_binding`]): a result identified from the graph alone
//! carries no lineage in its digest, so a revision never moves it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt;

use crate::ExternalRefusal;

mod classify;
mod lineage;
mod membership;
mod obligations;
mod pooling;
mod proposal;
mod revalidation;
#[cfg(test)]
mod tests;

pub use classify::{
    RevisionClass, RevisionClassification, classify_retirement, classify_revision, revision_intent,
};
pub use lineage::{
    MECHANISM_REVISION_VERSION, MechanismLineage, MechanismRevision, MechanismVersion,
    MechanismVersionId, RevisionContext, RevisionOperation, RevisionRoute, VersionStatus,
    mechanism_structure_identity, mechanism_version_id,
};
pub use membership::{
    EvidenceMembership, EvidenceRole, LineageStep, MembershipReport, RetiredMembershipSource,
    ReuseRecord, check_lineage_memberships, check_memberships, check_stacking_memberships,
};
pub use obligations::{
    IdentificationBasis, IdentificationObligation, IdentificationReuse, MechanismPremises,
    RevisionOutcome, UnresolvedRevisionIssue, assess_revision, check_identification_reuse,
    declaration_obligations,
};
pub use pooling::{
    Exchangeability, JointBetweenKind, JointEvidenceDependence, JointPoolingAdmission,
    JointPoolingCoordinate, JointPoolingDeclaration, JointPoolingMember, PoolingAdmission,
    PoolingMember, check_joint_pooling_admission, check_pooling_admission,
};
pub use proposal::{
    ClassVerdict, DiscoveredClass, DiscoveredEdge, DiscoveredEndpoint, DiscoveredMark,
    DiscoveredStructureView, LiveMechanism, ProposalInput, ProposalKind, ProposalReport,
    ProposedChange, ProposedMechanism, RevisionProposal, RevisionProposalId, propose_revisions,
    propose_revisions_in_class,
};
pub use revalidation::{
    MechanismRevisionRevalidation, MechanismRevisionScene, RevisionClaim, RevisionClaimKind,
    RevisionClaimRevalidation, RevisionReason, revalidate_mechanism_revision,
    revision_graph_refusal, source_effects,
};

/// Stage reported by every refusal of this module.
pub const MECHANISM_REVISION_STAGE: &str = "revise";

/// A typed refusal of the revision lifecycle.
///
/// Every refusal has a registered reason code and a namespaced detail of the
/// `mechanism_revision` family; [`Self::to_external`] gives the shared structured form.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MechanismRevisionRefusal {
    /// Registered runtime-refusal reason code.
    pub code: &'static str,
    /// Namespaced detail, `mechanism_revision.<slot>`.
    pub detail: &'static str,
    /// The version, source, claim or coordinate refused.
    pub subject: String,
    /// What would have been accepted, when a comparison failed.
    pub expected: Option<String>,
    /// What was supplied, when a comparison failed.
    pub supplied: Option<String>,
    /// What the caller can do about it.
    pub remedy: &'static str,
}

impl MechanismRevisionRefusal {
    /// A refusal with no expected or supplied text.
    #[must_use]
    pub fn new(
        code: &'static str,
        detail: &'static str,
        subject: impl Into<String>,
        remedy: &'static str,
    ) -> Self {
        Self { code, detail, subject: subject.into(), expected: None, supplied: None, remedy }
    }

    /// Record what would have been accepted.
    #[must_use]
    pub fn with_expected(mut self, expected: impl Into<String>) -> Self {
        self.expected = Some(expected.into());
        self
    }

    /// Record what was supplied.
    #[must_use]
    pub fn with_supplied(mut self, supplied: impl Into<String>) -> Self {
        self.supplied = Some(supplied.into());
        self
    }

    /// The shared structured refusal.
    #[must_use]
    pub fn to_external(&self) -> ExternalRefusal {
        let mut refusal = ExternalRefusal::new(self.code, MECHANISM_REVISION_STAGE, self.detail)
            .with_offending(self.subject.clone())
            .with_remedy(self.remedy);
        if let Some(expected) = &self.expected {
            refusal = refusal.with_expected(expected.clone());
        }
        if let Some(supplied) = &self.supplied {
            refusal = refusal.with_supplied(supplied.clone());
        }
        refusal
    }
}

impl From<MechanismRevisionRefusal> for ExternalRefusal {
    fn from(refusal: MechanismRevisionRefusal) -> Self {
        refusal.to_external()
    }
}

impl fmt::Display for MechanismRevisionRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {} ({})", self.detail, self.subject, self.remedy)
    }
}

impl std::error::Error for MechanismRevisionRefusal {}

/// Shorthand used inside the module.
pub(crate) type Refusals = Vec<MechanismRevisionRefusal>;
