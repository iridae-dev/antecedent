//! The lifecycle of a mechanism composition: versions, alternatives, stacking, partial
//! pooling and the claims that rest on them.
//!
//! A [`PreparedMechanismComposition`] is a set of fitted conditional mechanisms. A
//! [`MechanismRevisionSession`] holds the *lineage* of those mechanisms
//! ([`MechanismLineage`]): every version, what produced it and where it stands. The rules
//! (classification, identification reuse, evidence memberships, claim revalidation) are the
//! ones of [`antecedent_contract::mechanism_revision`]; this module routes the numerical
//! operations through them and adds none of its own.
//!
//! # Operations
//!
//! * [`MechanismRevisionSession::introduce`] makes the first version of every mechanism of a
//!   composition.
//! * [`MechanismRevisionSession::refit`] is the refit path that
//!   [`PreparedMechanismComposition::refresh_mechanisms`] forwards to: the same numbers, the
//!   same kept plan, the same refusals, and in addition a version in the lineage, the
//!   classification of the revision and the decision whether an earlier identification
//!   derivation may still be used.
//! * [`MechanismRevisionSession::specialize`], [`MechanismRevisionSession::add_alternative`],
//!   [`MechanismRevisionSession::merge`], [`MechanismRevisionSession::supersede`] and
//!   [`MechanismRevisionSession::retire`] are the other lineage operations.
//!
//! Every operation returns a [`MechanismRevisionReport`]: one [`RevisionOutcome`] per revised version.
//! Open identification, unresolved evidence overlaps and the rest stay in the outcome as
//! data. A derivation that [`RevisionOutcome::reuse`] says requires re-identification is never
//! reused silently; a caller that asks for reuse
//! ([`RevisionOptions::require_derivation_reuse`]) gets a typed refusal that names each
//! obligation, and the session is left as it was.
//!
//! # Structure uncertainty
//!
//! [`MechanismRevisionSession::stack`] weights alternative compositions by predictive
//! stacking (Yao, Vehtari, Simpson and Gelman 2018) on validation evidence retained apart from
//! the fit, the selection and the proposal evidence. The ledger decides the independence;
//! an overlap, or one the ledger cannot compute, is refused before any weight is formed. The
//! stack is a predictive mixture, not a posterior model probability. Its weights have their own
//! basis, [`StructuralWeightBasis::PredictiveStacking`](crate::result::StructuralWeightBasis::PredictiveStacking), and
//! [`StackedMechanismComposition::decide`] evaluates a decision contract over the structures with
//! `evaluate_structural`, weighting each structure by its stacking weight and reporting that
//! basis. The structures without weights are [`StackedMechanismComposition::structural_scenarios`].
//!
//! # Value of information
//!
//! [`StackedMechanismComposition::decision_prior`] expresses the stacked structures as a
//! weighted belief over one scalar decision state (structure labels retained).
//! [`StackedDecisionPrior::state_prior`] is that belief as the prior of a design-ranking
//! request, and the value of a proposed study over the structures is the value of
//! [`crate::analysis::design_ranking::evaluate`] on it, with every check of that route: source
//! overlap, cost units, the prior the signals name and the candidates. The value is conditional
//! on the stack, not a posterior over structures, and carries no coverage claim; see
//! [`StackedDecisionPrior`].
//!
//! # Heterogeneity
//!
//! [`MechanismRevisionSession::pool`] partially pools a parent mechanism and its contextual
//! specializations under a declared exchangeability, admitted only when the ledger shows the
//! evidence pairwise independent. The pooled mechanisms are returned as
//! [`MechanismInput`]s that compose again.
//!
//! # Dependent claims
//!
//! [`RevisionVerification::verify`] compares two [`MechanismRevisionScene`]s and classifies each
//! claim as still valid, to be recomputed or withdrawn, with the reasons in revision terms. A
//! withdrawn source of the evidence ledger reaches the claims through the versions fitted on it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use antecedent_contract::ExternalRefusal;
use antecedent_contract::ScientificQuantity;
use antecedent_contract::evidence_ledger::SourceId;
use antecedent_contract::mechanism_revision::LineageStep;
pub use antecedent_contract::mechanism_revision::{
    EvidenceMembership, EvidenceRole, MechanismVersionId, RevisionContext,
};
use antecedent_contract::mechanism_revision::{
    Exchangeability as DeclaredExchangeability, IdentificationBasis, IdentificationObligation,
    IdentificationReuse, MechanismLineage, MechanismPremises, MechanismRevision,
    MechanismRevisionRefusal, MechanismRevisionRevalidation, MechanismRevisionScene,
    MembershipReport, PoolingAdmission, PoolingMember, RevisionClaim, RevisionClaimKind,
    RevisionClaimRevalidation, RevisionOutcome, RevisionRoute, UnresolvedRevisionIssue,
    assess_revision, check_lineage_memberships, check_memberships, check_pooling_admission,
    check_stacking_memberships, classify_retirement, classify_revision, declaration_obligations,
    mechanism_structure_identity, revalidate_mechanism_revision, revision_graph_refusal,
};
use antecedent_core::{CanonicalWriter, ExecutionContext, ScientificTarget, SemanticDigest};
use antecedent_design::decision_structural::{
    AtomEvidence, StructuralAtom, StructuralDecisionResult, StructuralError, evaluate_structural,
};
use antecedent_design::{DecisionContract, StructuralPolicy};
use antecedent_identify::CompiledIdentificationProduct;
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_io_core::mechanism_revision_artifact::{
    MECHANISM_REVISION_ARTIFACT_FEATURE, MechanismRevisionArtifactError,
    MechanismRevisionArtifactWire, PoolingPremisesWire, PoolingUnitWire, RevisionPayloadWire,
    StackedCandidateInput, StackedPremisesWire,
};
pub use antecedent_model::compose::SampleTable;
pub use antecedent_model::compose::pooling::{
    ContinuityHandling, Exchangeability as ModelExchangeability, PoolingTarget, TauTreatment,
};
use antecedent_model::compose::pooling::{
    FiniteUnit, LinearGaussianUnit, PooledMechanism, PooledMechanisms, PoolingError,
    PoolingOptions, PoolingUnit, pool_mechanism_parameters,
};
use antecedent_model::compose::stacked::{
    Candidate, NormalMixture, StackedDistribution, StackedError, StackedFinite, StackedFitOptions,
    StackedFunctionalUncertainty, StackedLinearGaussian, StackedProbability, StackedWeights,
    finite_log_probability_matrix, finite_log_probability_matrix_under,
    linear_gaussian_log_density_matrix, linear_gaussian_log_density_matrix_under,
    mechanisms_law_evidence,
};
pub use antecedent_model::compose::stacked::{CandidateDependence, FiniteValidationRows};
use antecedent_model::compose::{
    ComposedFinite, ComposedLinearGaussian, CompositionError, MeanContrast, MechanismForm,
};
use antecedent_stats::result_law::LawEvidence;
use antecedent_stats::stacking::{StackingError, StackingInput, StackingOptions};

pub(super) mod identity;
mod joint;
mod proposals;
use super::supplied_identity::Wire;
use identity::question;
pub use joint::{JointBetweenSpec, JointMemberSpec, JointPoolingSpec, JointWithinSpec};
use proposals::LineageAudit;
pub use proposals::{
    ClassVerdict, DiscoveredEdge, DiscoveredEndpoint, DiscoveredMark, DiscoveredStructureView,
    ProposalKind, ProposalReport, ProposedChange, ProposedMechanism, RevisionProposal,
    RevisionProposalId,
};
mod voi;
#[doc(hidden)]
pub use voi::candidate_class_key;
pub use voi::{
    StackedDecisionPrior, StackedDecisionState, StackedPriorConfig, StackedWeightBasis,
    StateUncertainty,
};

#[doc(hidden)]
pub use antecedent_io_core::mechanism_revision_artifact::{
    ConsumedMechanismRevision, ConsumedRevisionPayload, PoolingResultWire, StackedQueryWire,
    StackedResultWire,
};

use super::StudyBuilder;
use super::evidence_ledger::EvidenceLedgerSession;
use super::mechanism_composition::{
    DependenceInput, MechanismCompositionRefusal, MechanismCompositionRequest, MechanismInput,
    MechanismRefit, MechanismSource, PreparedMechanismComposition, declaration_of,
    dependence_describes_estimates, joint_law_not_for_revised_estimates,
    model_refusal as composition_refusal, publish_mechanism_in,
};

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "mechanism-revision";

type Refusal = MechanismCompositionRefusal;

const STACKED_CELL: crate::planner::lowered::ProgramCell =
    crate::planner::lowered::ProgramCell::MechanismRevisionStackedComposition;
const POOLING_CELL: crate::planner::lowered::ProgramCell =
    crate::planner::lowered::ProgramCell::MechanismPartialPooling;
const INTERVENTIONAL_CELL: crate::planner::lowered::ProgramCell =
    crate::planner::lowered::ProgramCell::MechanismRevisionInterventionalStacking;
const PROPOSALS_CELL: crate::planner::lowered::ProgramCell =
    crate::planner::lowered::ProgramCell::MechanismRevisionDiscoveryProposals;
const JOINT_CELL: crate::planner::lowered::ProgramCell =
    crate::planner::lowered::ProgramCell::MechanismJointPartialPooling;

// ---------------------------------------------------------------------------- refusals

fn from_contract(refusals: &[MechanismRevisionRefusal]) -> Refusal {
    Refusal { refusals: refusals.iter().map(MechanismRevisionRefusal::to_external).collect() }
}

fn from_one(refusal: &MechanismRevisionRefusal) -> Refusal {
    Refusal::one(refusal.to_external())
}

fn refusal_of(
    code: &'static str,
    stage: &'static str,
    detail: &'static str,
    subject: impl Into<String>,
) -> Refusal {
    Refusal::of(code, stage, detail, subject)
}

fn unbound(subject: impl Into<String>) -> Refusal {
    refusal_of(
        antecedent_core::reason_code!("invalid_argument"),
        "revise",
        antecedent_core::reason_details::mechanism_revision::VERSION_UNBOUND,
        subject,
    )
}

fn unsupported(subject: impl Into<String>) -> Refusal {
    refusal_of(
        antecedent_core::reason_code!("route_not_supported"),
        "revise",
        antecedent_core::reason_details::mechanism_revision::REQUEST_UNSUPPORTED,
        subject,
    )
}

fn artifact_refusal(error: &MechanismRevisionArtifactError) -> Refusal {
    let refusals = error.refusals();
    if refusals.is_empty() {
        return refusal_of(
            antecedent_core::reason_code!("invalid_argument"),
            "consume",
            antecedent_core::reason_details::mechanism_revision::ARTIFACT_UNREPLAYABLE,
            error.to_string(),
        );
    }
    Refusal { refusals }
}

/// The refusal of a composition error under this module's own details: a cancellation raised
/// inside a candidate's sampling or contrast reports the revision's cancellation, not the
/// composition's.
fn model_refusal(error: CompositionError) -> Refusal {
    match error {
        CompositionError::Cancelled => cancelled(),
        other => composition_refusal(other),
    }
}

fn stacked_refusal(error: StackedError) -> Refusal {
    use antecedent_core::reason_details::mechanism_revision as detail;
    let invalid = antecedent_core::reason_code!("invalid_argument");
    match error {
        StackedError::Composition(inner) => model_refusal(inner),
        StackedError::Stacking(StackingError::Cancelled) => cancelled(),
        StackedError::Stacking(StackingError::Search { stop, summary, .. }) => {
            search_refusal(stop, "stack", summary)
        }
        StackedError::Stacking(StackingError::CandidateCount { .. })
        | StackedError::TooFewCandidates { .. }
        | StackedError::DuplicateLabel(_)
        | StackedError::IncompatibleCandidate { .. } => {
            refusal_of(invalid, "stack", detail::STACKING_CANDIDATES_INVALID, error.to_string())
        }
        StackedError::Stacking(StackingError::EmptyValidation)
        | StackedError::MissingVariable(_)
        | StackedError::MalformedRows(_)
        | StackedError::NonFiniteObservation { .. }
        | StackedError::SingularCandidate { .. }
        | StackedError::NonFiniteDensity { .. }
        | StackedError::ZeroProbabilityCell { .. }
        | StackedError::UnknownLevel { .. } => {
            refusal_of(invalid, "stack", detail::STACKING_VALIDATION_INVALID, error.to_string())
        }
        StackedError::RegimeCount { .. } => {
            refusal_of(invalid, "stack", detail::INTERVENTIONAL_REGIME_MISSING, error.to_string())
        }
        StackedError::UnknownIntervenedVariable { .. } => refusal_of(
            antecedent_core::reason_code!("unknown_variable"),
            "stack",
            detail::INTERVENTIONAL_UNKNOWN_VARIABLE,
            error.to_string(),
        ),
        StackedError::DegenerateInterventionalRow { .. } => {
            refusal_of(invalid, "stack", detail::INTERVENTIONAL_DEGENERATE_ROW, error.to_string())
        }
        StackedError::InvalidWeights(_) | StackedError::Unsupported(_) => {
            unsupported(error.to_string())
        }
        other => refusal_of(invalid, "stack", detail::NUMERICAL_FAILURE, other.to_string()),
    }
}

/// The refusal of an execution cancelled before a revision result was formed.
pub(super) fn cancelled() -> Refusal {
    refusal_of(
        antecedent_core::reason_code!("cancelled_no_claim"),
        "revise",
        antecedent_core::reason_details::mechanism_revision::CANCELLED,
        "cancelled before a revision result was formed; this is not a verdict on the mechanisms",
    )
}

pub(super) fn check_cancelled(ctx: &ExecutionContext) -> Result<(), Refusal> {
    if ctx.cancellation.is_cancelled() {
        return Err(cancelled());
    }
    Ok(())
}

/// A quote the execution cannot admit, under the stop code of its receipt.
fn search_refusal(stop: &'static str, stage: &'static str, summary: String) -> Refusal {
    if stop == antecedent_core::SearchStop::Cancelled.code() {
        return refusal_of(
            antecedent_core::reason_code!("cancelled_no_claim"),
            stage,
            antecedent_core::reason_details::mechanism_revision::CANCELLED,
            summary,
        );
    }
    refusal_of(antecedent_core::reason_code!("execution_resource_limit"), stage, stop, summary)
}

fn pooling_refusal(error: &PoolingError) -> Refusal {
    refusal_of(
        antecedent_core::reason_code!("invalid_argument"),
        "pool",
        antecedent_core::reason_details::mechanism_revision::POOLING_INPUTS_INVALID,
        error.to_string(),
    )
}

fn structural_refusal(error: &StructuralError) -> Refusal {
    refusal_of(
        error.reason_code(),
        "decide",
        antecedent_core::reason_details::mechanism_revision::DECISION_UNSATISFIED,
        format!("{error:?}"),
    )
}

/// Publish through the program family of a mechanism revision operation.
///
/// `question` identifies every input of the call ([`question_of`]): the program of one call is
/// not the program of another.
fn publish_revision<T>(
    ctx: Option<&ExecutionContext>,
    cell: crate::planner::lowered::ProgramCell,
    entry: &'static str,
    question: [u8; 32],
    compute: impl FnOnce(Option<&ExecutionContext>) -> Result<T, Refusal>,
) -> Result<T, Refusal> {
    publish_mechanism_in(ctx, cell, entry, question, compute).map_err(|mut refusal| {
        // A publication refusal names the revision family's own detail.
        for item in &mut refusal.refusals {
            if item.detail
                == antecedent_core::reason_details::mechanism_composition::PUBLICATION_NOT_SUPPORTED
            {
                antecedent_core::reason_details::mechanism_revision::PUBLICATION_NOT_SUPPORTED
                    .clone_into(&mut item.detail);
            }
        }
        refusal
    })
}

/// Mix a lineage binding into an identity.
///
/// Without a binding the identity is returned unchanged, so a result identified from the graph
/// alone keeps the identity it had before lineages existed.
pub(super) fn bind_identity(identity_hex: String, binding: Option<SemanticDigest>) -> String {
    let Some(binding) = binding else { return identity_hex };
    let mut writer = CanonicalWriter::new("antecedent.mechanism_revision.bound_identity");
    writer.text(&identity_hex).bytes(binding.as_bytes());
    writer.finish_hex()
}

// ---------------------------------------------------------------------------- options

/// A retained identification derivation, the target it answers and the composition it was
/// derived for.
///
/// Whether the derivation may be used for a revised composition is decided by the premises of
/// the composition it was derived for (its mechanisms' contexts, parents and shared latent
/// causes, and its admissions) against the premises of the revised one, never by the session's
/// own history: a product derived for another graph is not reusable here.
#[derive(Clone, Copy, Debug)]
pub struct RetainedDerivation<'a> {
    /// The compiled identification product of the earlier derivation.
    pub product: &'a CompiledIdentificationProduct,
    /// The scientific target the derivation is wanted for.
    pub target: &'a ScientificTarget,
    /// The composition the product was derived for.
    pub derived_for: &'a PreparedMechanismComposition,
}

/// An identification derivation with the target and composition it was made for, owned so it
/// outlives the session it was read from.
#[derive(Clone, Debug)]
pub struct OwnedDerivation {
    /// The compiled identification product.
    pub product: CompiledIdentificationProduct,
    /// The scientific target it was derived for.
    pub target: ScientificTarget,
    /// The composition it was derived for.
    pub derived_for: PreparedMechanismComposition,
    /// The digest of that composition's premises.
    pub premises_hex: String,
}

impl OwnedDerivation {
    /// The derivation as JSON: the scientific target and the compiled identification in their
    /// wire forms, the digest of the premises it was made for, and whether the effect is
    /// identified.
    ///
    /// # Errors
    /// A target or product that cannot be encoded.
    pub fn to_wire_json(&self) -> Result<String, Refusal> {
        let wire = |why: String| unsupported(why);
        let target = antecedent_io_core::scientific_target_wire::ScientificTargetWire::from_domain(
            &self.target,
        )
        .map_err(|e| wire(e.to_string()))?;
        let product =
            antecedent_io_core::compiled_identification_wire::CompiledIdentificationWire::from_domain(
                &self.product,
                &self.target,
            )
            .map_err(|e| wire(e.to_string()))?;
        let identified =
            self.product.outcome() == antecedent_identify::IdentificationOutcome::Identified;
        serde_json::to_string(&serde_json::json!({
            "target": target,
            "product": product,
            "premises": self.premises_hex,
            "identified": identified,
        }))
        .map_err(|e| wire(e.to_string()))
    }

    /// The derivation as options retain it.
    #[must_use]
    pub const fn retained(&self) -> RetainedDerivation<'_> {
        RetainedDerivation {
            product: &self.product,
            target: &self.target,
            derived_for: &self.derived_for,
        }
    }
}

/// What a revision is checked against.
#[derive(Clone, Debug, Default)]
pub struct RevisionOptions<'a> {
    /// The evidence roles of the revision. Needs [`Self::ledger`] when not empty.
    pub memberships: Vec<EvidenceMembership>,
    /// The evidence ledger that decides overlap and standing.
    pub ledger: Option<&'a EvidenceLedgerSession>,
    /// The identification derivation made for the earlier mechanisms, when one is retained.
    /// It is validated against its target before it can be reused.
    pub derivation: Option<RetainedDerivation<'a>>,
    /// Refuse the revision when the retained derivation may not be reused, naming each
    /// obligation, instead of reporting the open identification in the outcome.
    pub require_derivation_reuse: bool,
}

impl RevisionOptions<'_> {
    fn target_identity(&self) -> [u8; 32] {
        self.derivation.map_or([0; 32], |d| *d.target.identity().as_bytes())
    }

    fn check_derivation(&self) -> Result<(), Refusal> {
        if let Some(derivation) = &self.derivation {
            derivation.product.validate_target(derivation.target).map_err(|error| {
                refusal_of(
                    antecedent_core::reason_code!("claim_revalidation_required"),
                    "revise",
                    antecedent_core::reason_details::mechanism_revision::DERIVATION_TARGET_INVALID,
                    error.to_string(),
                )
            })?;
        }
        Ok(())
    }

    /// These options with `memberships` in place of their own.
    fn with_memberships(&self, memberships: Vec<EvidenceMembership>) -> Self {
        Self { memberships, ..self.clone() }
    }

    /// The memberships of a revision that declares `declarations`, with the fit evidence taken
    /// from the declarations: an evidence identity that is a source of the ledger is the fit
    /// evidence of the mechanism, so the `Fit` role is derived from it when the revision lists
    /// none and must contain it when the revision lists one. The role and the declaration are
    /// one record, not two that can disagree.
    fn linked(
        &self,
        declarations: &[&antecedent_contract::MechanismDeclaration],
    ) -> Result<Vec<EvidenceMembership>, Refusal> {
        let mut memberships = self.memberships.clone();
        let Some(ledger) = self.ledger else { return Ok(memberships) };
        let mut fit: Vec<SourceId> = Vec::with_capacity(declarations.len());
        for declaration in declarations {
            // Against a ledger, the evidence a mechanism declares is a source of that ledger: an
            // identity the ledger does not hold would reach no claim and could not be withdrawn.
            match SourceId::from_hex(declaration.evidence_id.trim())
                .filter(|id| ledger.ledger().source(*id).is_some())
            {
                Some(id) => fit.push(id),
                None => {
                    return Err(refusal_of(
                        antecedent_core::reason_code!("invalid_argument"),
                        "revise",
                        antecedent_core::reason_details::mechanism_revision::EVIDENCE_NOT_IN_LEDGER,
                        declaration.evidence_id.clone(),
                    ));
                }
            }
        }
        fit.sort_unstable();
        fit.dedup();
        if fit.is_empty() {
            return Ok(memberships);
        }
        match memberships.iter_mut().find(|m| m.role == EvidenceRole::Fit) {
            Some(existing) => {
                if let Some(missing) = fit.iter().find(|id| !existing.sources.contains(id)) {
                    return Err(refusal_of(
                        antecedent_core::reason_code!("invalid_argument"),
                        "revise",
                        antecedent_core::reason_details::mechanism_revision::MEMBERSHIP_FIT_UNLINKED,
                        missing.to_hex(),
                    ));
                }
            }
            None => memberships.push(EvidenceMembership::new(EvidenceRole::Fit, fit)),
        }
        Ok(memberships)
    }

    fn membership_report(&self) -> Result<Option<MembershipReport>, Refusal> {
        if self.memberships.is_empty() {
            return Ok(None);
        }
        let ledger = self.ledger.ok_or_else(|| {
            refusal_of(
                antecedent_core::reason_code!("invalid_argument"),
                "revise",
                antecedent_core::reason_details::mechanism_revision::MEMBERSHIP_SOURCE_UNKNOWN,
                "ledger",
            )
        })?;
        check_memberships(ledger.ledger(), &self.memberships)
            .map(Some)
            .map_err(|r| from_contract(&r))
    }
}

/// The result of one lineage operation.
#[derive(Clone, Debug)]
pub struct MechanismRevisionReport {
    outcomes: Vec<RevisionOutcome>,
}

impl MechanismRevisionReport {
    /// One outcome per revised version, in the order of the revision.
    #[must_use]
    pub fn outcomes(&self) -> &[RevisionOutcome] {
        &self.outcomes
    }

    /// The versions the revision created.
    #[must_use]
    pub fn versions(&self) -> Vec<MechanismVersionId> {
        self.outcomes.iter().filter_map(|o| o.version).collect()
    }

    /// Whether every earlier identification derivation may still be used.
    #[must_use]
    pub fn derivation_reusable(&self) -> bool {
        self.outcomes.iter().all(|o| o.reuse.is_reusable())
    }

    /// Whether nothing is left open.
    #[must_use]
    pub fn is_settled(&self) -> bool {
        self.outcomes.iter().all(RevisionOutcome::is_settled)
    }

    /// One typed refusal per open issue, for a caller that cannot proceed past them.
    #[must_use]
    pub fn refusals(&self) -> Vec<ExternalRefusal> {
        self.outcomes.iter().flat_map(RevisionOutcome::refusals).map(|r| r.to_external()).collect()
    }
}

/// What re-identifying the mechanism that `revised` declares in place of `previous` owes: the one
/// determination every operation reads, so a change of latent causes is a change of latent
/// causes whichever operation makes it.
fn reuse_from_declarations(
    previous: &antecedent_contract::MechanismDeclaration,
    revised: &antecedent_contract::MechanismDeclaration,
    variable: &str,
) -> IdentificationReuse {
    let obligations = declaration_obligations(variable, previous, revised);
    if obligations.is_empty() {
        IdentificationReuse::Reusable
    } else {
        IdentificationReuse::RequiresReidentification { obligations }
    }
}

/// The reuse decision for a derivation of the mechanisms before a revision and the mechanisms
/// after it. The derivation's own composition, when one is retained, is what it was derived
/// for; otherwise the composition before the revision stands for it.
fn reuse_between(
    options: &RevisionOptions<'_>,
    before: &PreparedMechanismComposition,
    after: &PreparedMechanismComposition,
) -> IdentificationReuse {
    let target = options.target_identity();
    let derived = match &options.derivation {
        Some(derivation) => derivation.derived_for,
        None => before,
    };
    IdentificationBasis::new(target, MechanismPremises::from_plan(derived.plan())).reuse_against(
        &IdentificationBasis::new(target, MechanismPremises::from_plan(after.plan())),
    )
}

/// Refuse a revision that leaves the retained derivation unusable for the composition it
/// produces, when the caller asked for reuse. Only the reuse of the *composition* is asked: a
/// version that does not stand for its variable (an alternative, a specialization, a retired or
/// superseded spare) leaves the composition, and so its derivation, as it was.
fn require_reuse(
    options: &RevisionOptions<'_>,
    composition_reuse: &[&IdentificationReuse],
) -> Result<(), Refusal> {
    if !options.require_derivation_reuse {
        return Ok(());
    }
    let mut refusals = Vec::new();
    for reuse in composition_reuse {
        refusals.extend(reuse.refusals());
    }
    if refusals.is_empty() { Ok(()) } else { Err(from_contract(&refusals)) }
}

// ---------------------------------------------------------------------------- session

/// A composition's mechanisms as versions of a lineage.
#[derive(Clone, Debug)]
pub struct MechanismRevisionSession {
    lineage: MechanismLineage,
    inputs: BTreeMap<MechanismVersionId, MechanismInput>,
    current: BTreeMap<String, MechanismVersionId>,
    base: MechanismCompositionRequest,
    composition: Option<PreparedMechanismComposition>,
    audit: LineageAudit,
    /// The roles and ledger sources of the revision that made each version.
    evidence: BTreeMap<MechanismVersionId, Vec<EvidenceMembership>>,
    /// The versions made from a discovered structure.
    from_proposals: BTreeSet<MechanismVersionId>,
}

/// The composition of the versions in `current`.
///
/// The declared graph of the request is the graph of its mechanisms: every edge into a
/// variable is a parent of that variable's mechanism. A version swapped in for a variable
/// therefore carries its own parents, and the declared edges into the variable become those
/// parents; the composition checks (declared edges against parents, acyclicity, shared
/// latents, admissions, coordinates) then judge the whole candidate as they judge any
/// composition. A joint law or cross-covariance declared for the base estimates describes only
/// those estimates, so a swapped-in estimate under one is refused as a refit is.
fn rebuild(
    base: &MechanismCompositionRequest,
    current: &BTreeMap<String, MechanismVersionId>,
    inputs: &BTreeMap<MechanismVersionId, MechanismInput>,
    ctx: &ExecutionContext,
) -> Result<Option<PreparedMechanismComposition>, Refusal> {
    let mut request = base.clone();
    let mut mechanisms = Vec::with_capacity(base.mechanisms.len());
    let mut swapped: Vec<(String, Vec<String>)> = Vec::new();
    for mechanism in &base.mechanisms {
        let variable = &mechanism.declaration.output.variable_id;
        let Some(input) = current.get(variable).and_then(|id| inputs.get(id)) else {
            return Ok(None);
        };
        if input != mechanism {
            let mut parents: Vec<String> =
                input.declaration.parents.iter().map(|p| p.variable_id.clone()).collect();
            parents.sort();
            parents.dedup();
            swapped.push((variable.clone(), parents));
        }
        mechanisms.push(input.clone());
    }
    if !swapped.is_empty() && dependence_describes_estimates(&base.dependence) {
        return Err(joint_law_not_for_revised_estimates());
    }
    for (variable, parents) in &swapped {
        request.edges.retain(|(_, child)| child != variable);
        request.edges.extend(parents.iter().map(|parent| (parent.clone(), variable.clone())));
    }
    request.mechanisms = mechanisms;
    StudyBuilder::mechanism_composition(request, ctx).map(Some)
}

impl MechanismRevisionSession {
    /// Introduce the mechanisms of `composition` as the first versions of a lineage.
    ///
    /// # Errors
    /// A declaration the lineage refuses (a blank fit or evidence identity, a malformed
    /// output coordinate).
    pub fn introduce(composition: PreparedMechanismComposition) -> Result<Self, Refusal> {
        let base = composition.request().clone();
        let mut lineage = MechanismLineage::new();
        let mut inputs = BTreeMap::new();
        let mut current = BTreeMap::new();
        for input in &base.mechanisms {
            let id = lineage
                .apply(MechanismRevision::introduce(declaration_of(input)))
                .map_err(|r| from_one(&r))?;
            current.insert(input.declaration.output.variable_id.clone(), id);
            inputs.insert(id, input.clone());
        }
        let composition =
            composition.with_lineage(&lineage).with_versions(current.values().copied());
        Ok(Self {
            lineage,
            inputs,
            current,
            base,
            composition: Some(composition),
            audit: LineageAudit::default(),
            evidence: BTreeMap::new(),
            from_proposals: BTreeSet::new(),
        })
    }

    /// The lineage.
    #[must_use]
    pub const fn lineage(&self) -> &MechanismLineage {
        &self.lineage
    }

    /// Declare that a study rests on the fitted mechanisms of this session: the lineage keys the
    /// retention of the study's identification when the study is also given a mechanism program
    /// ([`StudyBuilder::mechanisms`]), and never when it is identified from the graph alone.
    ///
    /// What the study rests on is the structure of the live mechanisms of its variables, not the
    /// whole lineage: a refit of the numbers, a spare alternative or a mechanism of a variable the
    /// study does not have leaves it as it was, and the study is refused when the session's
    /// mechanisms do not have the parents its own graph gives them.
    #[must_use]
    pub fn bind_study(&self, builder: StudyBuilder) -> StudyBuilder {
        builder.mechanism_lineage(self.lineage.clone()).mechanism_structure(self.live_structure())
    }

    /// The structure of the live mechanism of each variable of the target composition.
    fn live_structure(&self) -> Vec<super::execute::LiveMechanismStructure> {
        self.current
            .iter()
            .filter_map(|(variable, id)| {
                let declaration = &self.lineage.version(*id)?.declaration;
                let mut parents: Vec<String> =
                    declaration.parents.iter().map(|p| p.variable_id.clone()).collect();
                parents.sort();
                parents.dedup();
                Some(super::execute::LiveMechanismStructure {
                    variable: variable.clone(),
                    parents,
                    identity: mechanism_structure_identity(declaration),
                })
            })
            .collect()
    }

    /// The hex identity a study identified conditional on the fitted mechanisms of this session
    /// is bound to (see [`Self::bind_study`]): the structure of the live mechanisms.
    #[must_use]
    pub fn study_binding_hex(&self) -> Option<String> {
        let mut writer = CanonicalWriter::new("antecedent.mechanism_revision.study_binding");
        let structure = self.live_structure();
        writer.word(structure.len() as u64);
        for mechanism in &structure {
            writer.text(&mechanism.variable).bytes(mechanism.identity.as_bytes());
        }
        Some(writer.finish_hex())
    }

    /// The composition of the live mechanisms of the target context, carrying the lineage.
    ///
    /// # Errors
    /// A mechanism of the composition was retired and not replaced.
    pub fn composition(&self) -> Result<&PreparedMechanismComposition, Refusal> {
        self.composition.as_ref().ok_or_else(|| unbound("composition"))
    }

    /// Refuse a derivation retained for premises other than the session's current ones: the
    /// composition it was made for is no longer the one a revision starts from, so its reuse
    /// cannot be judged and it is derived again.
    ///
    /// # Errors
    /// A derivation whose premises digest differs from the current composition's.
    pub fn require_derivation_current(&self, premises_hex: &str) -> Result<(), Refusal> {
        if self.composition()?.premises_digest_hex() == premises_hex {
            return Ok(());
        }
        Err(refusal_of(
            antecedent_core::reason_code!("claim_revalidation_required"),
            "revise",
            antecedent_core::reason_details::mechanism_revision::DERIVATION_NOT_CURRENT,
            premises_hex.to_owned(),
        ))
    }

    /// The identification of the average effect of `treatment` on `outcome` under the declared
    /// graph of the session's composition, retained as a derivation: the product and the target
    /// it was made for, with the composition it was made for. A later revision is judged
    /// against the premises of that composition.
    ///
    /// # Errors
    /// A variable the composition does not hold, a declared graph that does not identify the
    /// effect, a target that cannot be built, or cancellation.
    pub fn retained_derivation(
        &self,
        treatment: &str,
        outcome: &str,
        ctx: &ExecutionContext,
    ) -> Result<OwnedDerivation, Refusal> {
        check_cancelled(ctx)?;
        let composition = self.composition()?;
        let graph = composition.accepted_graph()?;
        let names = composition.variable_names();
        let id = |name: &str| {
            names
                .iter()
                .position(|n| n == name)
                .and_then(|i| u32::try_from(i).ok())
                .map(antecedent_core::VariableId::from_raw)
                .ok_or_else(|| unbound(name))
        };
        let query = antecedent_core::AverageEffectQuery::binary_ate(id(treatment)?, id(outcome)?);
        let units = self
            .inputs
            .values()
            .find(|i| i.declaration.output.variable_id == outcome)
            .map_or_else(|| "unspecified".to_owned(), |i| i.declaration.output.units.clone());
        let invalid = |why: String| unsupported(why);
        let target =
            crate::planner::linear_gaussian_scientific_problem_in_units(&query, false, &units)
                .map_err(|e| invalid(e.to_string()))?;
        let identification = crate::identify_api::identify_study_within(
            &graph,
            &antecedent_core::CausalQuery::AverageEffect(query),
            None,
            crate::support::StructureSource::Explicit,
            ctx,
        )
        .map_err(|e| invalid(e.to_string()))?;
        let crate::Identification::Point { result, .. } = &identification else {
            return Err(invalid("the declared graph is not a single graph".to_owned()));
        };
        let product = super::compiled_linear::retain_from_structure(result, &target)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(OwnedDerivation {
            product,
            target,
            premises_hex: composition.premises_digest_hex(),
            derived_for: composition.clone(),
        })
    }

    /// The version that stands for `variable` in the target composition.
    #[must_use]
    pub fn version_of(&self, variable: &str) -> Option<MechanismVersionId> {
        self.current.get(variable).copied()
    }

    /// The numbers of a version.
    #[must_use]
    pub fn input_of(&self, version: MechanismVersionId) -> Option<&MechanismInput> {
        self.inputs.get(&version)
    }

    /// The composition of the target context with the mechanism of each listed version in
    /// place of the current one of its variable. This is how alternatives become candidates.
    ///
    /// # Errors
    /// A version the session does not hold, or any prepare refusal of the swapped numbers.
    pub fn composition_with(
        &self,
        versions: &[MechanismVersionId],
        ctx: &ExecutionContext,
    ) -> Result<PreparedMechanismComposition, Refusal> {
        check_cancelled(ctx)?;
        let mut current = self.current.clone();
        for id in versions {
            let version = self.lineage.version(*id).ok_or_else(|| unbound(id.to_hex()))?;
            current.insert(version.declaration.output.variable_id.clone(), *id);
        }
        let versions: Vec<MechanismVersionId> = current.values().copied().collect();
        rebuild(&self.base, &current, &self.inputs, ctx)?
            .map(|c| c.with_lineage(&self.lineage).with_versions(versions))
            .ok_or_else(|| unbound("composition"))
    }

    /// Refuse validation evidence an earlier step of this lineage used in any role.
    fn audit_options(&self, options: &RevisionOptions<'_>) -> Result<(), Refusal> {
        options
            .ledger
            .map_or(Ok(()), |ledger| self.audit.check(ledger.ledger(), &options.memberships))
    }

    fn rebind(&mut self) {
        if let Some(composition) = self.composition.take() {
            self.composition = Some(
                composition
                    .with_lineage(&self.lineage)
                    .with_versions(self.current.values().copied()),
            );
        }
    }

    fn current_input(
        &self,
        variable: &str,
    ) -> Result<(MechanismVersionId, &MechanismInput), Refusal> {
        let id = self.current.get(variable).copied().ok_or_else(|| unbound(variable))?;
        let input = self.inputs.get(&id).ok_or_else(|| unbound(variable))?;
        Ok((id, input))
    }

    /// Record the roles of a completed step and the sources the versions it made rest on.
    fn record_step(&mut self, versions: &[MechanismVersionId], memberships: &[EvidenceMembership]) {
        self.audit.record(memberships);
        if memberships.is_empty() {
            return;
        }
        for version in versions {
            self.evidence.insert(*version, memberships.to_vec());
        }
    }

    /// The ledger sources of every role of the revision that made each version.
    fn evidence_sources(&self) -> BTreeMap<MechanismVersionId, Vec<SourceId>> {
        self.evidence
            .iter()
            .map(|(version, memberships)| {
                let mut sources: Vec<SourceId> =
                    memberships.iter().flat_map(|m| m.sources.iter().copied()).collect();
                sources.sort_unstable();
                sources.dedup();
                (*version, sources)
            })
            .collect()
    }

    /// The fit evidence recorded for a version: its `Fit` sources, and its declared evidence
    /// identity when that is a source of the ledger.
    fn recorded_evidence(
        &self,
        version: MechanismVersionId,
        ledger: &EvidenceLedgerSession,
    ) -> BTreeSet<SourceId> {
        let mut recorded: BTreeSet<SourceId> = self
            .evidence
            .get(&version)
            .into_iter()
            .flatten()
            .filter(|m| m.role == EvidenceRole::Fit)
            .flat_map(|m| m.sources.iter().copied())
            .collect();
        if let Some(declared) = self.lineage.version(version) {
            recorded.extend(
                SourceId::from_hex(declared.declaration.evidence_id.trim())
                    .filter(|id| ledger.ledger().source(*id).is_some()),
            );
        }
        recorded
    }

    /// The fit evidence of a pooling member, from the record of the revisions that made its
    /// versions (one version, or every version of a joint member): their recorded sources. A
    /// member the session holds no record for takes the sources the caller names. Sources the
    /// caller names that are not the recorded ones are refused, naming the first version whose
    /// record differs: pooling restates nothing the lineage already knows.
    pub(super) fn bound_evidence(
        &self,
        versions: &[MechanismVersionId],
        named: &[SourceId],
        ledger: &EvidenceLedgerSession,
    ) -> Result<Vec<SourceId>, Refusal> {
        let recorded: BTreeSet<SourceId> =
            versions.iter().flat_map(|v| self.recorded_evidence(*v, ledger)).collect();
        if recorded.is_empty() {
            return Ok(named.to_vec());
        }
        let named_set: BTreeSet<SourceId> = named.iter().copied().collect();
        if !named_set.is_empty() && named_set != recorded {
            let culprit = versions
                .iter()
                .find(|v| !self.recorded_evidence(**v, ledger).is_subset(&named_set))
                .or_else(|| versions.first())
                .map_or_else(
                    String::new,
                    antecedent_contract::mechanism_revision::MechanismVersionId::to_hex,
                );
            return Err(refusal_of(
                antecedent_core::reason_code!("invalid_argument"),
                "pool",
                antecedent_core::reason_details::mechanism_revision::POOLING_EVIDENCE_UNBOUND,
                culprit,
            ));
        }
        Ok(recorded.into_iter().collect())
    }

    /// Refit mechanisms on new evidence: a new version of each, superseding the one refitted.
    ///
    /// The composition is refitted by [`PreparedMechanismComposition::refresh_mechanisms`]
    /// (its numbers, kept plan and refusals are unchanged). The outcome says whether an
    /// identification derivation made for the earlier mechanisms is still valid: it is when
    /// the target and the mechanism premises (admissions, contexts, parents, shared causes)
    /// are unchanged, which a refit under the same coordinates leaves them.
    ///
    /// # Errors
    /// A refusal of the refresh, of the lineage, of the memberships, a retained derivation that
    /// does not validate against its target, or (when asked) a derivation that may not be
    /// reused. The session is unchanged on a refusal.
    #[allow(clippy::needless_pass_by_value)] // owned inputs are the session's consuming-style API
    pub fn refit(
        &mut self,
        refits: Vec<MechanismRefit>,
        dependence: Option<DependenceInput>,
        options: &RevisionOptions<'_>,
        ctx: &ExecutionContext,
    ) -> Result<MechanismRevisionReport, Refusal> {
        check_cancelled(ctx)?;
        options.check_derivation()?;
        let before = self.composition()?.clone();
        let (next, _) = before.refit_mechanisms(refits.clone(), dependence, ctx)?;
        let mut revised_inputs = Vec::with_capacity(refits.len());
        for refit in &refits {
            let new_input = next
                .request()
                .mechanisms
                .iter()
                .find(|m| m.declaration.output.variable_id == refit.variable_id)
                .ok_or_else(|| unbound(refit.variable_id.clone()))?;
            revised_inputs.push(new_input);
        }
        let declarations: Vec<antecedent_contract::MechanismDeclaration> =
            revised_inputs.iter().map(|i| declaration_of(i)).collect();
        let linked = options.linked(&declarations.iter().collect::<Vec<_>>())?;
        let options = &options.with_memberships(linked);
        let membership = options.membership_report()?;
        self.audit_options(options)?;
        let reuse = reuse_between(options, &before, &next);
        let mut lineage = self.lineage.clone();
        let mut inputs = self.inputs.clone();
        let mut current = self.current.clone();
        let mut outcomes = Vec::with_capacity(refits.len());
        let mut created = Vec::with_capacity(refits.len());
        for (refit, new_input) in refits.iter().zip(revised_inputs) {
            let (previous_id, previous_input) = self.current_input(&refit.variable_id)?;
            let previous = declaration_of(previous_input);
            let revised = declaration_of(new_input);
            let id = lineage
                .apply(MechanismRevision::refit(previous_id, revised.clone()))
                .map_err(|r| from_one(&r))?;
            outcomes.push(assess_revision(
                Some(id),
                &previous,
                &revised,
                reuse.clone(),
                membership.clone(),
            ));
            inputs.insert(id, new_input.clone());
            current.insert(refit.variable_id.clone(), id);
            created.push(id);
        }
        require_reuse(options, &[&reuse])?;
        self.base = next.request().clone();
        self.lineage = lineage;
        self.inputs = inputs;
        self.current = current;
        self.composition = Some(next);
        self.rebind();
        self.record_step(&created, &options.memberships);
        Ok(MechanismRevisionReport { outcomes })
    }

    /// A version of the mechanism of `variable` for another population or regime, derived from
    /// the live one; the parent stays live. The numbers are those of `input`, fitted in
    /// `context` on evidence of their own.
    ///
    /// A specialization is a different population or regime, so it classifies as needing
    /// re-identification: an identification derivation of the parent's composition is not
    /// carried over to it. The target composition is unchanged, so a derivation of it stays
    /// usable and the request for reuse is never refused by a specialization.
    ///
    /// # Errors
    /// A declaration whose output is not in `context`, or a refusal of the lineage or of the
    /// memberships.
    pub fn specialize(
        &mut self,
        variable: &str,
        context: RevisionContext,
        input: MechanismInput,
        options: &RevisionOptions<'_>,
    ) -> Result<MechanismRevisionReport, Refusal> {
        options.check_derivation()?;
        let (base_id, base_input) = self.current_input(variable)?;
        let previous = declaration_of(base_input);
        let revised = declaration_of(&input);
        let options = &options.with_memberships(options.linked(&[&revised])?);
        let membership = options.membership_report()?;
        self.audit_options(options)?;
        let mut lineage = self.lineage.clone();
        let id = lineage
            .apply(MechanismRevision::specialize(base_id, context, revised.clone()))
            .map_err(|r| from_one(&r))?;
        let reuse = reuse_from_declarations(&previous, &revised, variable);
        let outcome = assess_revision(Some(id), &previous, &revised, reuse, membership);
        self.lineage = lineage;
        self.inputs.insert(id, input);
        self.rebind();
        self.record_step(&[id], &options.memberships);
        Ok(MechanismRevisionReport { outcomes: vec![outcome] })
    }

    /// A second live version of the mechanism of `variable` in the same context, declared as an
    /// alternative to the current one. The current version still stands for the composition;
    /// use [`Self::composition_with`] to compose with the alternative and [`Self::stack`] to
    /// weight them.
    ///
    /// # Errors
    /// As [`Self::specialize`]; an alternative that declares what a live version of its slot
    /// already declares is refused.
    pub fn add_alternative(
        &mut self,
        variable: &str,
        input: MechanismInput,
        options: &RevisionOptions<'_>,
    ) -> Result<MechanismRevisionReport, Refusal> {
        options.check_derivation()?;
        let (base_id, base_input) = self.current_input(variable)?;
        let previous = declaration_of(base_input);
        let revised = declaration_of(&input);
        let options = &options.with_memberships(options.linked(&[&revised])?);
        let membership = options.membership_report()?;
        self.audit_options(options)?;
        let mut lineage = self.lineage.clone();
        let id = lineage
            .apply(MechanismRevision::add_alternative(base_id, revised.clone()))
            .map_err(|r| from_one(&r))?;
        let reuse = reuse_from_declarations(&previous, &revised, variable);
        let outcome = assess_revision(Some(id), &previous, &revised, reuse, membership);
        self.lineage = lineage;
        self.inputs.insert(id, input);
        self.rebind();
        self.record_step(&[id], &options.memberships);
        Ok(MechanismRevisionReport { outcomes: vec![outcome] })
    }

    /// Replace the live versions `parents` of one output coordinate by one merged version.
    /// The merged version stands for the variable in the composition, which is recompiled.
    ///
    /// # Errors
    /// A refusal of the lineage (parents that are not live or do not share a coordinate), of
    /// the memberships, of the recompilation (a joint law declared for the estimates replaced
    /// refuses as a refit does), or (when asked) a derivation that may not be reused.
    #[allow(clippy::needless_pass_by_value)] // owned inputs are the session's consuming-style API
    pub fn merge(
        &mut self,
        parents: Vec<MechanismVersionId>,
        input: MechanismInput,
        options: &RevisionOptions<'_>,
        ctx: &ExecutionContext,
    ) -> Result<MechanismRevisionReport, Refusal> {
        check_cancelled(ctx)?;
        options.check_derivation()?;
        let revised = declaration_of(&input);
        let options = &options.with_memberships(options.linked(&[&revised])?);
        let membership = options.membership_report()?;
        self.audit_options(options)?;
        let variable = revised.output.variable_id.clone();
        let mut previous = Vec::with_capacity(parents.len());
        for parent in &parents {
            let input = self.inputs.get(parent).ok_or_else(|| unbound(parent.to_hex()))?;
            previous.push(declaration_of(input));
        }
        let mut lineage = self.lineage.clone();
        let id = lineage
            .apply(MechanismRevision::merge(parents.clone(), revised.clone()))
            .map_err(|r| from_one(&r))?;
        let mut inputs = self.inputs.clone();
        inputs.insert(id, input);
        let mut current = self.current.clone();
        if current.get(&variable).is_some_and(|c| parents.contains(c)) {
            current.insert(variable.clone(), id);
        }
        let composition = rebuild(&self.base, &current, &inputs, ctx)?;
        let reuse =
            self.premises_reuse(composition.as_ref(), options, &variable, &previous, &revised);
        let outcomes: Vec<RevisionOutcome> = previous
            .iter()
            .map(|p| assess_revision(Some(id), p, &revised, reuse.clone(), membership.clone()))
            .collect();
        require_reuse(options, &[&reuse])?;
        self.lineage = lineage;
        self.inputs = inputs;
        self.current = current;
        self.composition = composition;
        self.rebind();
        self.record_step(&[id], &options.memberships);
        Ok(MechanismRevisionReport { outcomes })
    }

    /// Replace the live version `target` by the live version `by` of the same variable. No
    /// version is created. When `target` stood for its variable in the composition, `by` takes
    /// its place and the composition is recompiled.
    ///
    /// # Errors
    /// As [`Self::merge`].
    pub fn supersede(
        &mut self,
        target: MechanismVersionId,
        by: MechanismVersionId,
        options: &RevisionOptions<'_>,
        ctx: &ExecutionContext,
    ) -> Result<MechanismRevisionReport, Refusal> {
        check_cancelled(ctx)?;
        options.check_derivation()?;
        let membership = options.membership_report()?;
        self.audit_options(options)?;
        let old_input = self.inputs.get(&target).ok_or_else(|| unbound(target.to_hex()))?;
        let new_input = self.inputs.get(&by).ok_or_else(|| unbound(by.to_hex()))?;
        let previous = declaration_of(old_input);
        let revised = declaration_of(new_input);
        let variable = previous.output.variable_id.clone();
        let mut lineage = self.lineage.clone();
        lineage.apply(MechanismRevision::supersede(target, by)).map_err(|r| from_one(&r))?;
        let mut current = self.current.clone();
        let replaces_current = current.get(&variable) == Some(&target);
        if replaces_current {
            current.insert(variable.clone(), by);
        }
        let composition = if replaces_current {
            rebuild(&self.base, &current, &self.inputs, ctx)?
        } else {
            self.composition.clone()
        };
        let reuse = if replaces_current {
            self.premises_reuse(
                composition.as_ref(),
                options,
                &variable,
                std::slice::from_ref(&previous),
                &revised,
            )
        } else {
            reuse_from_declarations(&previous, &revised, &variable)
        };
        let outcome = assess_revision(Some(by), &previous, &revised, reuse.clone(), membership);
        if replaces_current {
            require_reuse(options, &[&reuse])?;
        }
        self.lineage = lineage;
        self.current = current;
        self.composition = composition;
        self.rebind();
        self.record_step(&[], &options.memberships);
        Ok(MechanismRevisionReport { outcomes: vec![outcome] })
    }

    /// Retire the live version `target`. What rests on it is withdrawn; a retired version that
    /// stood for its variable in the composition leaves the composition without a mechanism for
    /// it, so [`Self::composition`] refuses until another version is introduced for it. A
    /// retired version the composition does not use leaves the composition, and so every
    /// identification derivation of it, as it was.
    ///
    /// # Errors
    /// A refusal of the lineage, or (when asked) a derivation that may not be reused, which
    /// the retirement of a mechanism the composition uses never is.
    pub fn retire(
        &mut self,
        target: MechanismVersionId,
        options: &RevisionOptions<'_>,
    ) -> Result<MechanismRevisionReport, Refusal> {
        options.check_derivation()?;
        let membership = options.membership_report()?;
        self.audit_options(options)?;
        let input = self.inputs.get(&target).ok_or_else(|| unbound(target.to_hex()))?;
        let variable = input.declaration.output.variable_id.clone();
        let mut lineage = self.lineage.clone();
        lineage.apply(MechanismRevision::retire(target)).map_err(|r| from_one(&r))?;
        let in_composition = self.current.get(&variable) == Some(&target);
        let (reuse, mut unresolved) = if in_composition {
            let obligations = vec![IdentificationObligation::MechanismSetChanged {
                variable_id: variable.clone(),
            }];
            (
                IdentificationReuse::RequiresReidentification { obligations: obligations.clone() },
                vec![UnresolvedRevisionIssue::OpenIdentification { obligations }],
            )
        } else {
            (IdentificationReuse::Reusable, Vec::new())
        };
        if let Some(report) = &membership {
            unresolved.extend(report.unresolved().iter().cloned());
        }
        unresolved.sort();
        unresolved.dedup();
        let outcome = RevisionOutcome {
            version: None,
            classification: classify_retirement(),
            reuse: reuse.clone(),
            unresolved,
            memberships: membership,
        };
        if in_composition {
            require_reuse(options, &[&reuse])?;
            self.current.remove(&variable);
            self.composition = None;
        }
        self.lineage = lineage;
        self.rebind();
        self.record_step(&[], &options.memberships);
        Ok(MechanismRevisionReport { outcomes: vec![outcome] })
    }

    /// The reuse decision when the composition was recompiled: the premises of the derivation's
    /// composition and the new plan compared; the declarations alone when it could not be
    /// recompiled.
    fn premises_reuse(
        &self,
        next: Option<&PreparedMechanismComposition>,
        options: &RevisionOptions<'_>,
        variable: &str,
        previous: &[antecedent_contract::MechanismDeclaration],
        revised: &antecedent_contract::MechanismDeclaration,
    ) -> IdentificationReuse {
        if let (Some(before), Some(after)) = (self.composition.as_ref(), next) {
            return reuse_between(options, before, after);
        }
        let mut obligations = Vec::new();
        for declaration in previous {
            obligations.extend(declaration_obligations(variable, declaration, revised));
        }
        obligations.push(IdentificationObligation::MechanismSetChanged {
            variable_id: variable.to_owned(),
        });
        obligations.sort();
        obligations.dedup();
        IdentificationReuse::RequiresReidentification { obligations }
    }

    // ------------------------------------------------------------------ claims

    /// A claim that rests on the listed versions: identified conditional on them, so a
    /// revision of any of them reaches it.
    #[must_use]
    pub fn model_conditional_claim(
        &self,
        key: &str,
        identity: SemanticDigest,
        quantity: SemanticDigest,
        versions: Vec<MechanismVersionId>,
    ) -> RevisionClaim {
        let mut claim = RevisionClaim::new(
            key,
            RevisionClaimKind::Result,
            identity,
            quantity,
            RevisionRoute::ModelConditional,
        );
        claim.versions = versions;
        claim
    }

    /// A claim identified from the graph alone: it rests on no mechanism, so a revision never
    /// reaches it.
    #[must_use]
    pub fn graph_identified_claim(
        &self,
        key: &str,
        identity: SemanticDigest,
        quantity: SemanticDigest,
    ) -> RevisionClaim {
        RevisionClaim::new(
            key,
            RevisionClaimKind::Result,
            identity,
            quantity,
            RevisionRoute::GraphIdentified,
        )
    }

    /// A claim whose route and derivation are read from its identification product, not
    /// asserted: it is identified conditional on the mechanisms when the product says it is
    /// model-conditional, and from the graph alone otherwise, and it carries the identity of the
    /// derivation it rests on.
    ///
    /// `versions` are the versions a model-conditional claim rests on; a claim identified from
    /// the graph alone rests on none.
    ///
    /// # Errors
    /// A graph-identified product with versions (the claim would depend on mechanisms its
    /// identification does not use), and a model-conditional product with none.
    pub fn claim_from_identification(
        &self,
        key: &str,
        identity: SemanticDigest,
        quantity: SemanticDigest,
        product: &CompiledIdentificationProduct,
        versions: Vec<MechanismVersionId>,
    ) -> Result<RevisionClaim, Refusal> {
        let model_conditional = product.claim_class()
            == antecedent_identify::IdentificationClaimClass::ModelConditional;
        if model_conditional == versions.is_empty() {
            return Err(refusal_of(
                antecedent_core::reason_code!("invalid_argument"),
                "revise",
                antecedent_core::reason_details::mechanism_revision::CLAIM_ROUTE_UNFOUNDED,
                key,
            ));
        }
        let mut claim = RevisionClaim::new(
            key,
            RevisionClaimKind::Result,
            identity,
            quantity,
            if model_conditional {
                RevisionRoute::ModelConditional
            } else {
                RevisionRoute::GraphIdentified
            },
        );
        claim.derivation = Some(product.identity());
        claim.versions = versions;
        Ok(claim)
    }

    /// Identity of the structure the target composition declares, read through the declared
    /// structure carrier every structural route reads.
    fn declared_structure_identity(&self) -> Option<SemanticDigest> {
        let graph = self.composition.as_ref()?.accepted_graph().ok()?;
        super::structure_members::DeclaredStructure::graph(graph).identity().ok()
    }

    /// The lineage and `claims` as one scene, to compare with a later one.
    #[must_use]
    pub fn scene(&self, claims: Vec<RevisionClaim>) -> MechanismRevisionScene {
        MechanismRevisionScene {
            lineage: self.lineage.clone(),
            claims,
            evidence: self.evidence_sources(),
            structure: self.declared_structure_identity(),
        }
    }

    /// Classify `claims` of this session against the scene `previous` was.
    ///
    /// # Errors
    /// A scene whose claim graph does not build.
    pub fn revalidate(
        &self,
        previous: &MechanismRevisionScene,
        claims: Vec<RevisionClaim>,
        ledger: &EvidenceLedgerSession,
    ) -> Result<RevisionVerification, Refusal> {
        RevisionVerification::verify(previous, &self.scene(claims), ledger)
    }

    // ------------------------------------------------------------------ stacking

    /// Stack alternative compositions on retained validation evidence.
    ///
    /// The ledger checks independent validation against fit, selection and proposal evidence.
    /// For rolling validation it checks each origin against its own training rows, and its
    /// test rows against selection and proposal evidence. These checks precede any weighting.
    ///
    /// # Errors
    /// The refusals of the membership check, fewer than two or incompatible candidates, rows
    /// that do not score, and cancellation.
    #[allow(
        clippy::needless_pass_by_value,
        clippy::too_many_lines,
        reason = "owned inputs are the session's consuming-style API; one stacking pass"
    )]
    pub fn stack(
        &self,
        candidates: Vec<StackCandidate>,
        validation: StackValidation,
        memberships: Vec<EvidenceMembership>,
        ledger: &EvidenceLedgerSession,
        config: StackingConfig,
        ctx: &ExecutionContext,
    ) -> Result<StackedMechanismComposition, Refusal> {
        check_cancelled(ctx)?;
        let (cell, entry) = match validation {
            StackValidation::Gaussian(_) | StackValidation::Finite(_) => {
                (STACKED_CELL, "antecedent.mechanism_revision.MechanismRevisionSession.stack")
            }
            StackValidation::GaussianInterventional { .. }
            | StackValidation::FiniteInterventional { .. } => (
                INTERVENTIONAL_CELL,
                "antecedent.mechanism_revision.MechanismRevisionSession.stack_interventional",
            ),
        };
        let question = question(entry, |d| {
            d.field("candidates", candidates.as_slice());
            d.field("validation", &validation);
            d.field("memberships", memberships.as_slice());
            d.field("config", &config);
        });
        publish_revision(Some(ctx), cell, entry, question, |scoped| {
            let ctx = scoped.unwrap_or(ctx);
            // The gate reads the ledger only; running it here lets the unit publish its own
            // overlap refusals.
            let report = check_stacking_memberships(ledger.ledger(), &memberships)
                .map_err(|r| from_contract(&r))?;
            self.audit.check(ledger.ledger(), &memberships)?;
            let history = self.audit.history();
            let selection_dependent = candidates.iter().any(|c| {
                c.composition
                    .composed_versions()
                    .iter()
                    .chain(c.version.iter())
                    .any(|v| self.from_proposals.contains(v))
            });
            let options = StackedFitOptions::new(config.replicates, config.seed)
                .with_stacking(config.stacking);
            let (stack, density) = match &validation {
                StackValidation::Gaussian(table) => {
                    let models: Vec<Candidate<ComposedLinearGaussian>> = candidates
                        .iter()
                        .map(|c| {
                            Ok(Candidate::new(c.label.clone(), c.composition.gaussian()?.clone()))
                        })
                        .collect::<Result<_, Refusal>>()?;
                    let density = linear_gaussian_log_density_matrix(&models, table, ctx)
                        .map_err(stacked_refusal)?;
                    let stack = StackedLinearGaussian::fit_from_log_densities(
                        models, &density, &options, ctx,
                    )
                    .map_err(stacked_refusal)?
                    .and_evidence(weight_evidence(&memberships));
                    (Stack::Gaussian(stack), density)
                }
                StackValidation::Finite(rows) => {
                    let models: Vec<Candidate<ComposedFinite>> = candidates
                        .iter()
                        .map(|c| {
                            Ok(Candidate::new(c.label.clone(), c.composition.finite()?.clone()))
                        })
                        .collect::<Result<_, Refusal>>()?;
                    let density = finite_log_probability_matrix(&models, rows, ctx)
                        .map_err(stacked_refusal)?;
                    let stack =
                        StackedFinite::fit_from_log_densities(models, &density, &options, ctx)
                            .map_err(stacked_refusal)?
                            .and_evidence(weight_evidence(&memberships));
                    (Stack::Finite(stack), density)
                }
                StackValidation::GaussianInterventional { table, regimes } => {
                    let models: Vec<Candidate<ComposedLinearGaussian>> = candidates
                        .iter()
                        .map(|c| {
                            Ok(Candidate::new(c.label.clone(), c.composition.gaussian()?.clone()))
                        })
                        .collect::<Result<_, Refusal>>()?;
                    let density =
                        linear_gaussian_log_density_matrix_under(&models, table, regimes, ctx)
                            .map_err(stacked_refusal)?;
                    let stack = StackedLinearGaussian::fit_from_log_densities(
                        models, &density, &options, ctx,
                    )
                    .map_err(stacked_refusal)?
                    .and_evidence(weight_evidence(&memberships));
                    (Stack::Gaussian(stack), density)
                }
                StackValidation::FiniteInterventional { rows, regimes } => {
                    let models: Vec<Candidate<ComposedFinite>> = candidates
                        .iter()
                        .map(|c| {
                            Ok(Candidate::new(c.label.clone(), c.composition.finite()?.clone()))
                        })
                        .collect::<Result<_, Refusal>>()?;
                    let density = finite_log_probability_matrix_under(&models, rows, regimes, ctx)
                        .map_err(stacked_refusal)?;
                    let stack =
                        StackedFinite::fit_from_log_densities(models, &density, &options, ctx)
                            .map_err(stacked_refusal)?
                            .and_evidence(weight_evidence(&memberships));
                    (Stack::Finite(stack), density)
                }
            };
            self.audit.record(&memberships);
            Ok(StackedMechanismComposition {
                stack,
                density,
                config,
                candidates,
                memberships,
                report,
                lineage: self.lineage.clone(),
                history,
                selection_dependent,
            })
        })
    }

    // ------------------------------------------------------------------ pooling

    fn pooling_member<'a>(
        &'a self,
        spec: &PoolingMemberSpec,
        ledger: &EvidenceLedgerSession,
    ) -> Result<(PoolingMember, &'a MechanismInput), Refusal> {
        let version =
            self.lineage.version(spec.version).ok_or_else(|| unbound(spec.version.to_hex()))?;
        let input = self.inputs.get(&spec.version).ok_or_else(|| unbound(spec.version.to_hex()))?;
        Ok((
            PoolingMember {
                version: spec.version,
                output: version.declaration.output.clone(),
                evidence: self.bound_evidence(&[spec.version], &spec.evidence, ledger)?,
            },
            input,
        ))
    }

    /// Refuse a specialization that differs from the parent in more than its population and
    /// regime: another parent set, other shared latent causes, another conditioning set, or
    /// another unit, transform or horizon of the output or of a parent is another mechanism,
    /// not another draw of one.
    pub(super) fn require_comparable(
        &self,
        parent: MechanismVersionId,
        child: MechanismVersionId,
    ) -> Result<(), Refusal> {
        use antecedent_contract::mechanism_revision::RevisionClass;
        let (Some(a), Some(b)) = (self.lineage.version(parent), self.lineage.version(child)) else {
            return Ok(());
        };
        let classification = classify_revision(&a.declaration, &b.declaration);
        if classification.has(RevisionClass::Structure)
            || classification.has(RevisionClass::Context)
            || classification.has(RevisionClass::Horizon)
        {
            return Err(refusal_of(
                antecedent_core::reason_code!("quantity_semantics_mismatch"),
                "pool",
                antecedent_core::reason_details::mechanism_revision::POOLING_MEMBERS_NOT_COMPARABLE,
                child.to_hex(),
            ));
        }
        Ok(())
    }

    /// Partially pool a parent mechanism and its contextual specializations.
    ///
    /// Admitted only when the exchangeability is declared under a named assumption, every
    /// specialization is the parent's quantity in another population or regime, and the
    /// ledger shows the evidence of all of them pairwise independent. The ledger is asked on a
    /// copy and never changes.
    ///
    /// # Errors
    /// The refusals of the admission gate, numbers that cannot be pooled (another family or
    /// structure, a parameter without a reported variance), and cancellation.
    pub fn pool(
        &self,
        request: &MechanismPoolingRequest,
        ledger: &EvidenceLedgerSession,
        ctx: &ExecutionContext,
    ) -> Result<PooledMechanismSet, Refusal> {
        check_cancelled(ctx)?;
        if let Some(joint) = &request.joint {
            return self.pool_joint(request, joint, ledger, ctx);
        }
        let (parent, parent_input) = self.pooling_member(&request.parent, ledger)?;
        let mut children = Vec::with_capacity(request.children.len());
        let mut child_inputs = Vec::with_capacity(request.children.len());
        for spec in &request.children {
            self.require_comparable(request.parent.version, spec.version)?;
            let (child, input) = self.pooling_member(spec, ledger)?;
            children.push(child);
            child_inputs.push(input);
        }
        let declared = match &request.assumption_id {
            Some(assumption_id) => {
                DeclaredExchangeability::Declared { assumption_id: assumption_id.clone() }
            }
            None => DeclaredExchangeability::Undeclared,
        };
        publish_revision(
            Some(ctx),
            POOLING_CELL,
            "antecedent.mechanism_revision.MechanismRevisionSession.pool",
            question("antecedent.mechanism_revision.MechanismRevisionSession.pool", |d| {
                d.field("request", request);
            }),
            |_scoped| {
                // The gate reads the ledger only; running it here lets the unit publish its own
                // exchangeability and overlap refusals.
                let admission =
                    check_pooling_admission(ledger.ledger(), &parent, &children, &declared)
                        .map_err(|r| from_contract(&r))?;
                let (parent_unit, parent_wire) = pooling_unit(parent_input, &request.parent)?;
                let mut units = Vec::with_capacity(children.len());
                let mut wires = Vec::with_capacity(children.len());
                for (input, spec) in child_inputs.iter().zip(&request.children) {
                    let (unit, wire) = pooling_unit(input, spec)?;
                    units.push(unit);
                    wires.push(wire);
                }
                let options = PoolingOptions::new(request.tau.clone(), request.continuity);
                let pooled = pool_mechanism_parameters(
                    &parent_unit,
                    &units,
                    request.exchangeability,
                    &options,
                )
                .map_err(|e| pooling_refusal(&e))?;
                let child_versions: Vec<MechanismVersionId> =
                    request.children.iter().map(|c| c.version).collect();
                let child_evidence: Vec<Vec<SourceId>> =
                    children.iter().map(|c| c.evidence.clone()).collect();
                let premises = PoolingPremisesWire::new(
                    &admission,
                    &child_versions,
                    &parent.evidence,
                    &child_evidence,
                    parent_wire,
                    wires,
                    request.exchangeability,
                    &request.tau,
                    request.continuity,
                )
                .map_err(|e| artifact_refusal(&e))?;
                Ok(PooledMechanismSet {
                    admission,
                    pooled,
                    parent: parent_input.clone(),
                    children: child_inputs.iter().map(|i| (*i).clone()).collect(),
                    premises: Some(premises),
                    lineage: self.lineage.clone(),
                    parent_version: request.parent.version,
                    child_versions,
                    evidence: pooled_sources(&parent.evidence, &children),
                    joint: None,
                })
            },
        )
    }
}

fn pooling_unit(
    input: &MechanismInput,
    spec: &PoolingMemberSpec,
) -> Result<(PoolingUnit, PoolingUnitWire), Refusal> {
    let form = input.source.form();
    let invalid = |message: &str| {
        refusal_of(
            antecedent_core::reason_code!("invalid_argument"),
            "pool",
            antecedent_core::reason_details::mechanism_revision::POOLING_INPUTS_INVALID,
            message.to_owned(),
        )
    };
    match &form {
        MechanismForm::LinearGaussian { .. } => {
            let uncertainty = input.uncertainty.as_ref().ok_or_else(|| {
                invalid("a pooled linear-Gaussian mechanism needs its reported parameter variances")
            })?;
            let unit = LinearGaussianUnit::new(&form, uncertainty, spec.log_sigma_standard_error)
                .map_err(|e| pooling_refusal(&e))?;
            let wire =
                PoolingUnitWire::linear_gaussian(&form, uncertainty, spec.log_sigma_standard_error)
                    .map_err(|e| artifact_refusal(&e))?;
            Ok((PoolingUnit::LinearGaussian(unit), wire))
        }
        MechanismForm::Tabular { .. } => {
            let unit = FiniteUnit::new(&form, &spec.row_counts).map_err(|e| pooling_refusal(&e))?;
            let wire = PoolingUnitWire::finite(&form, &spec.row_counts)
                .map_err(|e| artifact_refusal(&e))?;
            Ok((PoolingUnit::Finite(unit), wire))
        }
    }
}

// ---------------------------------------------------------------------------- stacking

/// One alternative composition of a stack.
#[derive(Clone, Debug)]
pub struct StackCandidate {
    /// Unique label of the candidate.
    pub label: String,
    /// The composition, compiled with this alternative's mechanisms (see
    /// [`MechanismRevisionSession::composition_with`]).
    pub composition: PreparedMechanismComposition,
    /// The lineage version of the alternative, when one stands for the candidate.
    pub version: Option<MechanismVersionId>,
}

impl StackCandidate {
    /// The identity of the structure the candidate stands for: its declared graph and the
    /// composition compiled for it. The label is a display name and never an identity.
    fn atom_id(&self) -> Result<String, Refusal> {
        let graph = self.composition.accepted_graph()?;
        let structure = super::structure_members::DeclaredStructure::graph(graph)
            .identity()
            .map_err(|e| unsupported(e.to_string()))?;
        Ok(format!("{}:{}", structure.to_hex(), self.composition.bound_identity_hex()))
    }
}

/// The retained validation evidence.
#[derive(Clone, Debug)]
pub enum StackValidation {
    /// Rows of a linear-Gaussian family, keyed by variable.
    Gaussian(SampleTable),
    /// Rows of level names of a finite family.
    Finite(FiniteValidationRows),
    /// Rows of a linear-Gaussian family, each observed under the intervention its regime lists:
    /// the variables fixed in that row and their values (empty for an observational row). A
    /// row contributes the density of its non-intervened variables under that intervention;
    /// the value recorded for an intervened variable is not scored.
    GaussianInterventional {
        /// The rows, keyed by variable.
        table: SampleTable,
        /// One regime per row.
        regimes: Vec<Vec<(String, f64)>>,
    },
    /// Rows of level names of a finite family, each observed under the intervention its regime
    /// lists; a row contributes the probability of its non-intervened cell under the
    /// truncated factorization of that intervention.
    FiniteInterventional {
        /// The rows.
        rows: FiniteValidationRows,
        /// One regime per row: the variables fixed and the levels they were fixed at.
        regimes: Vec<Vec<(String, String)>>,
    },
}

/// Controls of the stacking fit.
#[derive(Clone, Copy, Debug)]
pub struct StackingConfig {
    /// Bayesian-bootstrap replicates of the weights (zero for none).
    pub replicates: usize,
    /// Seed of the bootstrap.
    pub seed: u64,
    /// Convergence controls of the optimizer.
    pub stacking: StackingOptions,
}

impl StackingConfig {
    /// `replicates` bootstrap replicates from `seed` with default optimizer controls.
    #[must_use]
    pub fn new(replicates: usize, seed: u64) -> Self {
        Self { replicates, seed, stacking: StackingOptions::default() }
    }
}

#[derive(Clone, Debug)]
enum Stack {
    Gaussian(StackedLinearGaussian),
    Finite(StackedFinite),
}

/// A stacked predictive mixture of alternative compositions.
///
/// It is a predictive mixture on validation evidence, not a posterior model probability: its
/// weights make no claim about which structure is true.
#[derive(Clone, Debug)]
pub struct StackedMechanismComposition {
    stack: Stack,
    density: StackingInput,
    config: StackingConfig,
    candidates: Vec<StackCandidate>,
    memberships: Vec<EvidenceMembership>,
    report: MembershipReport,
    lineage: MechanismLineage,
    /// The roles of every earlier step of the lineage when the stack was fitted.
    history: Vec<LineageStep>,
    /// A candidate rests on a version made from a discovered structure.
    selection_dependent: bool,
}

/// One action of a decision over a stack: the regime its outcome column is read under and the
/// hard interventions that realize it.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionArm {
    /// The regime of the outcome under this action, as the decision contract names it.
    pub regime_id: String,
    /// `(variable, value)` hard interventions.
    pub interventions: Vec<(String, f64)>,
}

/// An exported revision artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct MechanismRevisionExport {
    /// The artifact bytes.
    pub bytes: Vec<u8>,
    /// Digest of the lineage, memberships, premises and query; a consumer that retains it
    /// independently refuses a consistently resealed edit.
    pub premises_digest: String,
}

impl StackedMechanismComposition {
    fn gaussian(&self) -> Result<&StackedLinearGaussian, Refusal> {
        match &self.stack {
            Stack::Gaussian(stack) => Ok(stack),
            Stack::Finite(_) => Err(unsupported("a Gaussian query was asked of a finite stack")),
        }
    }

    fn finite(&self) -> Result<&StackedFinite, Refusal> {
        match &self.stack {
            Stack::Finite(stack) => Ok(stack),
            Stack::Gaussian(_) => Err(unsupported("a finite query was asked of a Gaussian stack")),
        }
    }

    /// Refuse an interval over candidates a discovered structure proposed: a coefficient fitted
    /// after the structure was chosen from data carries no interval claim, and a mixture of such
    /// candidates inherits that. The point answers of the stack stand.
    fn require_interval_claimable(&self) -> Result<(), Refusal> {
        if self.selection_dependent {
            return Err(refusal_of(
                antecedent_core::reason_code!("route_not_supported"),
                "stack",
                antecedent_core::reason_details::mechanism_revision::INTERVAL_SELECTION_DEPENDENT,
                "a candidate rests on a version proposed from a discovered structure; the stacked answer is point-only",
            ));
        }
        Ok(())
    }

    fn weights_of(&self) -> &StackedWeights {
        match &self.stack {
            Stack::Gaussian(stack) => stack.weights(),
            Stack::Finite(stack) => stack.weights(),
        }
    }

    /// The candidate labels, in weight order.
    #[must_use]
    pub fn labels(&self) -> Vec<&str> {
        self.candidates.iter().map(|c| c.label.as_str()).collect()
    }

    /// The stacking weights: point weights, the fit and the bootstrap replicates.
    #[must_use]
    pub fn weights(&self) -> &StackedWeights {
        self.weights_of()
    }

    /// The evidence of the stacked law: the union of the candidates' mechanism
    /// evidence and the fit and validation sources this revision declared. A
    /// provenance label does not name observations, so a candidate that carries
    /// one leaves the union undeclared. The named sources would otherwise be
    /// only part of what the law rests on.
    ///
    /// The numerical answers ([`Self::outcome_mixture`], [`Self::outcome_distribution`],
    /// [`Self::sample`], [`Self::event_probability`]) are not declared laws and do
    /// not carry this themselves.
    #[must_use]
    pub fn evidence(&self) -> LawEvidence {
        match &self.stack {
            Stack::Gaussian(stack) => stack.evidence(),
            Stack::Finite(stack) => stack.evidence(),
        }
    }

    /// What the membership check found: declared reuse and retired sources.
    #[must_use]
    pub const fn membership_report(&self) -> &MembershipReport {
        &self.report
    }

    /// The stacked contrast `sum_k w_k c_k` of interventional means.
    ///
    /// # Errors
    /// A finite stack, or the refusals of the candidates' contrasts.
    pub fn mixture_mean_contrast(&self, contrast: &MeanContrast) -> Result<f64, Refusal> {
        publish_revision(
            None,
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.mixture_mean_contrast",
            question(
                "antecedent.mechanism_revision.StackedMechanismComposition.mixture_mean_contrast",
                |d| {
                    d.field("stack", self);
                    d.field("contrast", contrast);
                },
            ),
            |_| self.gaussian()?.mixture_mean_contrast(contrast).map_err(stacked_refusal),
        )
    }

    /// The uncertainty of the stacked contrast: the candidates' first-order parameter variance
    /// and the variance over the weight replicates, combined by the law of total variance.
    ///
    /// # Errors
    /// A finite stack, a candidate without a declared parameter law, or the refusals of the
    /// candidates' contrasts.
    pub fn mean_contrast_uncertainty(
        &self,
        contrast: &MeanContrast,
        dependence: CandidateDependence,
    ) -> Result<StackedFunctionalUncertainty, Refusal> {
        publish_revision(
            None,
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.mean_contrast_uncertainty",
            question(
                "antecedent.mechanism_revision.StackedMechanismComposition.mean_contrast_uncertainty",
                |d| {
                    d.field("stack", self);
                    d.field("contrast", contrast);
                    d.field("dependence", &dependence);
                },
            ),
            |_| {
                self.require_interval_claimable()?;
                self.gaussian()?
                    .mean_contrast_uncertainty(contrast, dependence)
                    .map_err(stacked_refusal)
            },
        )
    }

    /// The equal-tailed interval of the stacked outcome law at `level`.
    ///
    /// # Errors
    /// A finite stack, an unknown variable, or a level outside `(0, 1)`.
    pub fn outcome_interval(
        &self,
        interventions: &[(&str, f64)],
        outcome: &str,
        level: f64,
    ) -> Result<(f64, f64), Refusal> {
        publish_revision(
            None,
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.outcome_interval",
            question(
                "antecedent.mechanism_revision.StackedMechanismComposition.outcome_interval",
                |d| {
                    d.field("stack", self);
                    d.field("interventions", interventions);
                    d.field("outcome", outcome);
                    d.field("level", &level);
                },
            ),
            |_| {
                self.require_interval_claimable()?;
                self.gaussian()?
                    .outcome_interval(interventions, outcome, level)
                    .map_err(stacked_refusal)
            },
        )
    }

    /// The stacked law of `outcome` under `do(interventions)` as a mixture of normals.
    ///
    /// # Errors
    /// As [`Self::outcome_interval`].
    pub fn outcome_mixture(
        &self,
        interventions: &[(&str, f64)],
        outcome: &str,
    ) -> Result<NormalMixture, Refusal> {
        publish_revision(
            None,
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.outcome_mixture",
            question(
                "antecedent.mechanism_revision.StackedMechanismComposition.outcome_mixture",
                |d| {
                    d.field("stack", self);
                    d.field("interventions", interventions);
                    d.field("outcome", outcome);
                },
            ),
            |_| self.gaussian()?.outcome_mixture(interventions, outcome).map_err(stacked_refusal),
        )
    }

    /// The equal-tailed interval of the model-averaged contrast at `level`: the mixture of
    /// normals at each candidate's contrast and first-order variance, weighted by the stacking
    /// weights. It is claimed at the nominal level for candidates fitted on disjoint evidence
    /// when one candidate is the generating structure; no coverage is claimed otherwise.
    ///
    /// # Errors
    /// As [`Self::mean_contrast_uncertainty`].
    pub fn contrast_interval(
        &self,
        contrast: &MeanContrast,
        level: f64,
    ) -> Result<(f64, f64), Refusal> {
        publish_revision(
            None,
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.contrast_interval",
            question(
                "antecedent.mechanism_revision.StackedMechanismComposition.contrast_interval",
                |d| {
                    d.field("stack", self);
                    d.field("contrast", contrast);
                    d.field("level", &level);
                },
            ),
            |_| {
                self.require_interval_claimable()?;
                self.gaussian()?.contrast_interval(contrast, level).map_err(stacked_refusal)
            },
        )
    }

    /// Draw `n_rows` units from the stacked law under `do(interventions)`; a function of the
    /// context seed alone. Draws of this kind are what an expected-value-of-information
    /// analysis over the alternatives is built from.
    ///
    /// # Errors
    /// A finite stack, the refusals of the candidates' sampling, or cancellation.
    pub fn sample(
        &self,
        interventions: &[(&str, f64)],
        n_rows: usize,
        ctx: &ExecutionContext,
    ) -> Result<SampleTable, Refusal> {
        check_cancelled(ctx)?;
        publish_revision(
            Some(ctx),
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.sample",
            question("antecedent.mechanism_revision.StackedMechanismComposition.sample", |d| {
                d.field("stack", self);
                d.field("interventions", interventions);
                d.field("rows", &n_rows);
            }),
            |scoped| {
                let ctx = scoped.unwrap_or(ctx);
                self.gaussian()?.sample(interventions, n_rows, ctx).map_err(stacked_refusal)
            },
        )
    }

    /// The exact stacked distribution of a finite outcome under `do(interventions)`.
    ///
    /// # Errors
    /// A Gaussian stack, an unknown variable or level, or cancellation.
    pub fn outcome_distribution(
        &self,
        interventions: &[(&str, &str)],
        outcome: &str,
        ctx: &ExecutionContext,
    ) -> Result<StackedDistribution, Refusal> {
        check_cancelled(ctx)?;
        publish_revision(
            Some(ctx),
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.outcome_distribution",
            question(
                "antecedent.mechanism_revision.StackedMechanismComposition.outcome_distribution",
                |d| {
                    d.field("stack", self);
                    d.field("interventions", interventions);
                    d.field("outcome", outcome);
                },
            ),
            |scoped| {
                let ctx = scoped.unwrap_or(ctx);
                self.finite()?
                    .outcome_distribution(interventions, outcome, ctx)
                    .map_err(stacked_refusal)
            },
        )
    }

    /// The exact stacked probability of a finite event under `do(interventions)`.
    ///
    /// # Errors
    /// As [`Self::outcome_distribution`].
    pub fn event_probability(
        &self,
        interventions: &[(&str, &str)],
        event: &[(&str, &str)],
        ctx: &ExecutionContext,
    ) -> Result<StackedProbability, Refusal> {
        check_cancelled(ctx)?;
        publish_revision(
            Some(ctx),
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.event_probability",
            question(
                "antecedent.mechanism_revision.StackedMechanismComposition.event_probability",
                |d| {
                    d.field("stack", self);
                    d.field("interventions", interventions);
                    d.field("event", event);
                },
            ),
            |scoped| {
                let ctx = scoped.unwrap_or(ctx);
                self.finite()?.event_probability(interventions, event, ctx).map_err(stacked_refusal)
            },
        )
    }

    /// The identity of the composition a candidate was compiled to: the snapshot identity the
    /// evidence under that candidate carries.
    #[must_use]
    pub fn candidate_identity(&self, index: usize) -> Option<String> {
        self.candidates.get(index).map(|c| c.composition.bound_identity_hex())
    }

    /// The structures of the stack as atoms of a structural decision: each candidate is one
    /// structure and its stacking weight is its probability. `evidence` is the evidence under
    /// each structure, one entry per candidate in candidate order. Evaluated evidence names the
    /// composition of its candidate as its snapshot identity ([`Self::candidate_identity`]), so
    /// the draws of one structure are never read under another; [`Self::decide_over_arms`]
    /// builds that evidence from the compositions themselves.
    ///
    /// The probabilities are stacking weights ([`StructuralWeightBasis::PredictiveStacking`](crate::result::StructuralWeightBasis::PredictiveStacking)),
    /// a predictive mixture on validation evidence, not posterior model probabilities and never
    /// the probability that a structure is true. They belong to [`Self::decide`], which labels
    /// its result with that basis; the atoms are not an input of the inverse query or of the
    /// robust adapters, which read the structures without weights
    /// ([`Self::structural_scenarios`]). Each atom is identified by the identity of its
    /// declared structure; the label is a display name only.
    ///
    /// # Errors
    /// An evidence list of another length than the candidates, or evaluated evidence bound to
    /// another composition than its candidate's.
    #[doc(hidden)]
    pub fn structural_atoms(
        &self,
        evidence: Vec<AtomEvidence>,
    ) -> Result<Vec<StructuralAtom>, Refusal> {
        let weights = self.weights_of().weights();
        if evidence.len() != self.candidates.len() || weights.len() != self.candidates.len() {
            return Err(unsupported("one evidence entry per candidate is required"));
        }
        let mut atoms = Vec::with_capacity(evidence.len());
        for ((candidate, weight), evidence) in self.candidates.iter().zip(weights).zip(evidence) {
            if let AtomEvidence::Evaluated(artifact) = &evidence
                && artifact.metadata().identity.snapshot_id
                    != candidate.composition.bound_identity_hex()
            {
                return Err(refusal_of(
                    antecedent_core::reason_code!("invalid_argument"),
                    "decide",
                    antecedent_core::reason_details::mechanism_revision::ATOM_EVIDENCE_UNBOUND,
                    candidate.label.clone(),
                ));
            }
            atoms.push(StructuralAtom {
                id: candidate.atom_id()?,
                probability: Some(*weight),
                evidence,
            });
        }
        Ok(atoms)
    }

    /// The evidence under each structure drawn from that structure's own composition: for each
    /// arm the `outcome` under the arm's hard interventions, as one column of an aligned joint
    /// law whose rows share the noise of every variable (the noise of a variable is keyed by
    /// its name), bound to the candidate's composition by its snapshot identity.
    ///
    /// # Errors
    /// A non-Gaussian stack, an outcome the composition does not hold, a size outside the
    /// execution's admission, or cancellation.
    pub fn arm_evidence(
        &self,
        outcome: &ScientificQuantity,
        arms: &[DecisionArm],
        draws: usize,
        ctx: &ExecutionContext,
    ) -> Result<Vec<AtomEvidence>, Refusal> {
        check_cancelled(ctx)?;
        self.gaussian()?;
        publish_revision(
            Some(ctx),
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.arm_evidence",
            question(
                "antecedent.mechanism_revision.StackedMechanismComposition.arm_evidence",
                |d| {
                    d.field("stack", self);
                    d.field("outcome", outcome);
                    d.field("arms", arms);
                    d.field("draws", &draws);
                },
            ),
            |scoped| {
                let ctx = scoped.unwrap_or(ctx);
                let invalid = |why: String| unsupported(&why);
                let columns: Vec<ScientificQuantity> = arms
                    .iter()
                    .map(|arm| {
                        let mut q = outcome.clone();
                        q.regime_id.clone_from(&arm.regime_id);
                        q
                    })
                    .collect();
                let mut all = Vec::with_capacity(self.candidates.len());
                for candidate in &self.candidates {
                    let identity = candidate.composition.bound_identity_hex();
                    let mut per_arm: Vec<Vec<f64>> = Vec::with_capacity(arms.len());
                    for arm in arms {
                        let interventions: Vec<(&str, f64)> =
                            arm.interventions.iter().map(|(n, v)| (n.as_str(), *v)).collect();
                        let table = candidate.composition.sample(&interventions, draws, ctx)?;
                        let position = table
                            .variables
                            .iter()
                            .position(|v| *v == outcome.variable_id)
                            .ok_or_else(|| {
                                invalid(format!("no variable {}", outcome.variable_id))
                            })?;
                        per_arm.push(table.columns[position].clone());
                    }
                    let mut rows = Vec::with_capacity(draws * arms.len());
                    for row in 0..draws {
                        for column in &per_arm {
                            rows.push(column[row]);
                        }
                    }
                    let provenance = DistributionProvenance {
                        source_id: identity.clone(),
                        provider_id: "antecedent.mechanism_revision.stack_candidate".to_owned(),
                        rng_id: "noise_keyed_by_variable_name".to_owned(),
                        snapshot_id: identity,
                        causal_contract_id: "none_declared".to_owned(),
                    };
                    let law_identity = DistributionIdentity::new(
                        DistributionMeaningWire::InterventionalPredictive,
                        &columns,
                        DrawAlignment::Joint,
                        provenance,
                    )
                    .map_err(|e| invalid(e.to_string()))?;
                    // Draws from this candidate's composition. They rest on that
                    // composition's mechanisms. A provenance label does not name
                    // observations, so the artifact's evidence is undeclared.
                    let evidence =
                        mechanisms_law_evidence(&candidate.composition.spec().mechanisms);
                    let artifact = DistributionArtifact::new(
                        DistributionMetadata {
                            version: 1,
                            identity: law_identity,
                            axes: ["draw".to_owned(), "quantity".to_owned()],
                            shape: [draws, arms.len()],
                            weights: None,
                            supported: None,
                            calibration: DistributionCalibration::NotMeasured,
                            trust: DistributionTrust::Unverified,
                            legacy_posterior: None,
                            legacy_bindings: None,
                        },
                        rows,
                    )
                    .map(|artifact| artifact.with_evidence(evidence))
                    .map_err(|e| invalid(e.to_string()))?;
                    all.push(AtomEvidence::Evaluated(Box::new(artifact)));
                }
                Ok(all)
            },
        )
    }

    /// Decide over the stack with the evidence of each structure drawn from its own
    /// composition ([`Self::arm_evidence`]).
    ///
    /// # Errors
    /// As [`Self::arm_evidence`] and [`Self::decide`].
    pub fn decide_over_arms(
        &self,
        contract: &DecisionContract,
        outcome: &ScientificQuantity,
        arms: &[DecisionArm],
        draws: usize,
        ctx: &ExecutionContext,
    ) -> Result<StructuralDecisionResult, Refusal> {
        let evidence = self.arm_evidence(outcome, arms, draws, ctx)?;
        self.decide(contract, evidence)
    }

    /// The structures of the stack as the declared-structure carrier every structural route
    /// reads: one accepted graph per candidate (a DAG of the candidate's edges, an ADMG when it
    /// declares shared latent causes) with the stacking weights. Its identity commits to the
    /// graphs and the weights, not to the candidates' labels.
    ///
    /// # Errors
    /// A candidate whose declared graph cannot be built.
    pub fn declared_structure(
        &self,
    ) -> Result<super::structure_members::DeclaredStructure, Refusal> {
        let graphs = self
            .candidates
            .iter()
            .map(|c| {
                c.composition
                    .accepted_graph()
                    .map(|graph| graph.with_variable_names(&c.composition.variable_names()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(super::structure_members::DeclaredStructure::candidates(
            graphs,
            Some(self.weights_of().weights().to_vec()),
        ))
    }

    /// Evaluate `contract` over the structures of the stack with `evaluate_structural` under the
    /// structural policy the contract declares. The stacking weights are the atoms'
    /// probabilities; a policy that does not weight structures reads the same atoms without
    /// them, so a contract declaring `report_only`, `maximin` or `require_invariant_best_action`
    /// is answered as declared and its identity is the identity of the contract the caller
    /// supplied.
    ///
    /// # Errors
    /// The refusals of [`Self::structural_atoms`] and of the structural evaluation (an invalid
    /// contract, malformed structures).
    pub fn decide(
        &self,
        contract: &DecisionContract,
        evidence: Vec<AtomEvidence>,
    ) -> Result<StructuralDecisionResult, Refusal> {
        let mut atoms = self.structural_atoms(evidence)?;
        if contract.structural_policy != StructuralPolicy::BayesOverStructures {
            for atom in &mut atoms {
                atom.probability = None;
            }
        }
        publish_revision(
            None,
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.decide",
            question("antecedent.mechanism_revision.StackedMechanismComposition.decide", |d| {
                d.field("stack", self);
                d.field("contract", contract);
                d.field("atoms", atoms.as_slice());
            }),
            |_| {
                let result =
                    evaluate_structural(contract, &atoms).map_err(|e| structural_refusal(&e))?;
                self.refuse_disagreeing_decisions(&result)?;
                Ok(result)
            },
        )
    }

    /// A claim resting on this stack: a result identified conditional on every version the
    /// candidates are compiled from, not only on the alternatives that distinguish them.
    #[must_use]
    pub fn claim(&self, key: &str, quantity: SemanticDigest) -> RevisionClaim {
        let mut writer = CanonicalWriter::new("antecedent.mechanism_revision.stacked_claim");
        writer.word(self.candidates.len() as u64);
        let mut versions: Vec<MechanismVersionId> = Vec::new();
        for (candidate, weight) in self.candidates.iter().zip(self.weights_of().weights()) {
            writer.text(&candidate.label).real(*weight);
            writer.text(&candidate.composition.plan_identity_hex());
            let composed: Vec<MechanismVersionId> = antecedent_core::canonical_order::set(
                candidate
                    .composition
                    .composed_versions()
                    .iter()
                    .copied()
                    .chain(candidate.version)
                    .collect(),
            );
            writer.sorted_set(composed.clone(), |writer, version| {
                writer.bytes(version.as_bytes());
            });
            versions.extend(composed);
        }
        versions.sort();
        versions.dedup();
        let mut claim = RevisionClaim::new(
            key,
            RevisionClaimKind::Result,
            SemanticDigest::from_bytes(writer.finish()),
            quantity,
            RevisionRoute::ModelConditional,
        );
        claim.versions = versions;
        claim
    }

    /// Seal the stack's premises and one query into a `mechanism_revision_v1` artifact: the
    /// weights are fitted again and the query executed before anything is sealed.
    ///
    /// # Errors
    /// A candidate version the lineage does not hold, a failed replay or query, or cancellation.
    pub fn export(
        &self,
        query: StackedQueryWire,
        ctx: &ExecutionContext,
    ) -> Result<MechanismRevisionExport, Refusal> {
        check_cancelled(ctx)?;
        publish_revision(
            Some(ctx),
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.export",
            question("antecedent.mechanism_revision.StackedMechanismComposition.export", |d| {
                d.field("stack", self);
                d.field("query", &Wire(&query));
            }),
            |scoped| {
                let ctx = scoped.unwrap_or(ctx);
                let family = match &self.stack {
                    Stack::Gaussian(_) => "linear_gaussian",
                    Stack::Finite(_) => "finite",
                };
                let inputs: Vec<StackedCandidateInput<'_>> = self
                    .candidates
                    .iter()
                    .map(|c| StackedCandidateInput {
                        label: c.label.clone(),
                        version: c.version,
                        spec: c.composition.spec(),
                    })
                    .collect();
                let premises = StackedPremisesWire::fit(
                    family,
                    &inputs,
                    &self.density,
                    self.config.stacking,
                    self.config.replicates,
                    self.config.seed,
                    ctx,
                )
                .map_err(|e| artifact_refusal(&e))?;
                let history: Vec<Vec<EvidenceMembership>> =
                    self.history.iter().map(|step| step.memberships.clone()).collect();
                let wire = MechanismRevisionArtifactWire::seal_stacked_after(
                    &self.lineage,
                    &self.memberships,
                    &history,
                    premises,
                    query,
                    ctx,
                )
                .map_err(|e| artifact_refusal(&e))?;
                let bytes = wire.export().map_err(|e| artifact_refusal(&e))?;
                let bytes = crate::analysis::family_container::wrap_as(
                    FAMILY_KIND,
                    &wire.premises_digest,
                    &bytes,
                )
                .map_err(|e| artifact_refusal(&MechanismRevisionArtifactError::from(e)))?;
                Ok(MechanismRevisionExport { bytes, premises_digest: wire.premises_digest })
            },
        )
    }
}

// ---------------------------------------------------------------------------- pooling

/// One member of a partial pooling: the version, the ledger sources its fit rests on and the
/// numbers pooling needs beyond the mechanism itself.
#[derive(Clone, Debug)]
pub struct PoolingMemberSpec {
    /// The version in the session's lineage.
    pub version: MechanismVersionId,
    /// The ledger sources its fit rests on.
    pub evidence: Vec<SourceId>,
    /// Observations behind each row of a finite table, in row order; empty for a
    /// linear-Gaussian mechanism.
    pub row_counts: Vec<f64>,
    /// Standard error of `ln sigma` of a linear-Gaussian mechanism, when reported. Supply it for
    /// every unit or none.
    pub log_sigma_standard_error: Option<f64>,
}

/// A request to partially pool a parent and its specializations.
#[derive(Clone, Debug)]
pub struct MechanismPoolingRequest {
    /// The parent mechanism.
    pub parent: PoolingMemberSpec,
    /// The contextual specializations.
    pub children: Vec<PoolingMemberSpec>,
    /// Which units are exchangeable draws of the common distribution.
    pub exchangeability: ModelExchangeability,
    /// The named assumption under which the specializations are declared exchangeable around
    /// the parent. `None` declares nothing, and the pooling is refused.
    pub assumption_id: Option<String>,
    /// How the between-context variance is obtained.
    pub tau: TauTreatment,
    /// What to do with a conditional probability of exactly zero or one.
    pub continuity: ContinuityHandling,
    /// The joint declaration. With it the contexts are pooled jointly over an ordered coordinate
    /// vector and `tau`, `continuity`, `row_counts` and `log_sigma_standard_error` are not read
    /// (a joint pooling that supplies row counts or a residual-scale error is refused); without
    /// it the pooling is the scalar one.
    pub joint: Option<JointPoolingSpec>,
}

/// A partial pooling the gate admitted, with its pooled mechanisms.
#[derive(Clone, Debug)]
pub struct PooledMechanismSet {
    admission: PoolingAdmission,
    pooled: PooledMechanisms,
    parent: MechanismInput,
    children: Vec<MechanismInput>,
    premises: Option<PoolingPremisesWire>,
    joint: Option<Box<joint::JointState>>,
    lineage: MechanismLineage,
    parent_version: MechanismVersionId,
    child_versions: Vec<MechanismVersionId>,
    /// The fit sources of every member, each owned by the version that was fitted on it.
    evidence: Vec<SourceId>,
}

fn pooled_input(
    template: &MechanismInput,
    pooled: &PooledMechanism,
    admission: &PoolingAdmission,
) -> MechanismInput {
    let mut input = template.clone();
    input.source = match pooled.form() {
        MechanismForm::LinearGaussian { intercept, sigma, coefficients } => {
            MechanismSource::FittedLinear {
                intercept: *intercept,
                sigma: *sigma,
                coefficients: coefficients.clone(),
            }
        }
        MechanismForm::Tabular { levels, rows } => {
            MechanismSource::DeclaredTable { levels: levels.clone(), rows: rows.clone() }
        }
    };
    input.uncertainty = pooled.uncertainty().cloned();
    input.declaration.artifact_id =
        format!("mechanism_partial_pooling:{}", admission.identity().to_hex());
    input
}

/// Fit and validation sources the revision declared for the stack. A role that
/// was not declared contributes nothing: the mechanisms carry their own fit
/// identities, and validation is required before a stack is returned.
fn weight_evidence(memberships: &[EvidenceMembership]) -> LawEvidence {
    let mut evidence = LawEvidence::none();
    for role in [EvidenceRole::Fit, EvidenceRole::Validation] {
        if !memberships.iter().any(|membership| membership.role == role) {
            continue;
        }
        let sources = memberships
            .iter()
            .filter(|membership| membership.role == role)
            .flat_map(|membership| membership.sources.iter().map(SourceId::digest))
            .collect();
        evidence = evidence.union(&LawEvidence::declared(sources));
    }
    evidence
}

/// Every source of the members of a pooling, once.
fn pooled_sources(parent: &[SourceId], children: &[PoolingMember]) -> Vec<SourceId> {
    let mut sources: Vec<SourceId> = parent
        .iter()
        .copied()
        .chain(children.iter().flat_map(|c| c.evidence.iter().copied()))
        .collect();
    sources.sort_unstable();
    sources.dedup();
    sources
}

impl PooledMechanismSet {
    /// The `Fit` membership of a revision that declares the pooled mechanisms: the sources of
    /// every member of the pooling, so the versions made from it rest on all of them and
    /// withdrawing any one reaches them. The identity of the pooled mechanism commits to the
    /// admission, which names each member's sources.
    #[must_use]
    pub fn fit_evidence(&self) -> EvidenceMembership {
        EvidenceMembership::new(EvidenceRole::Fit, self.evidence.iter().copied())
    }

    /// What the admission gate granted.
    #[must_use]
    pub const fn admission(&self) -> &PoolingAdmission {
        &self.admission
    }

    /// The pooled mechanisms and the per-term summaries (between-context variance, common
    /// mean, each context's own weight). For a joint pooling these are the marginal summaries of the
    /// first pooled variable; the joint posterior is read through [`Self::joint`].
    #[must_use]
    pub const fn pooled(&self) -> &PooledMechanisms {
        &self.pooled
    }

    /// The pooled parent as the numbers of a mechanism of a composition. A pooled
    /// linear-Gaussian mechanism is labelled fitted; a pooled finite table is labelled declared.
    #[must_use]
    pub fn parent_input(&self) -> MechanismInput {
        pooled_input(&self.parent, self.pooled.parent(), &self.admission)
    }

    /// The pooled specialization `index` (in the order of the request) as the numbers of a
    /// mechanism of a composition.
    #[must_use]
    pub fn child_input(&self, index: usize) -> Option<MechanismInput> {
        let template = self.children.get(index)?;
        Some(pooled_input(template, self.pooled.children().get(index)?, &self.admission))
    }

    /// A claim resting on the pooled versions.
    #[must_use]
    pub fn claim(&self, key: &str, quantity: SemanticDigest) -> RevisionClaim {
        let mut claim = RevisionClaim::new(
            key,
            RevisionClaimKind::Result,
            self.admission.identity(),
            quantity,
            RevisionRoute::ModelConditional,
        );
        claim.versions = match &self.joint {
            Some(joint) => joint.admission.versions.iter().flatten().copied().collect(),
            None => std::iter::once(self.parent_version)
                .chain(self.child_versions.iter().copied())
                .collect(),
        };
        claim
    }

    /// Seal the pooling's premises and its pooled mechanisms into a `mechanism_revision_v1`
    /// artifact.
    ///
    /// # Errors
    /// A version the lineage does not hold, or a failed replay.
    pub fn export(&self, ctx: &ExecutionContext) -> Result<MechanismRevisionExport, Refusal> {
        check_cancelled(ctx)?;
        publish_revision(
            Some(ctx),
            if self.joint.is_some() { JOINT_CELL } else { POOLING_CELL },
            "antecedent.mechanism_revision.PooledMechanismSet.export",
            question("antecedent.mechanism_revision.PooledMechanismSet.export", |d| {
                d.field("pooling", self);
            }),
            |scoped| {
                let ctx = scoped.unwrap_or(ctx);
                let wire = match (&self.joint, &self.premises) {
                    (Some(joint), _) => MechanismRevisionArtifactWire::seal_joint_pooling(
                        &self.lineage,
                        &[],
                        joint.premises.clone(),
                        ctx,
                    ),
                    (None, Some(premises)) => MechanismRevisionArtifactWire::seal_pooling(
                        &self.lineage,
                        &[],
                        premises.clone(),
                    ),
                    (None, None) => return Err(unsupported("a pooling without premises")),
                }
                .map_err(|e| artifact_refusal(&e))?;
                let bytes = wire.export().map_err(|e| artifact_refusal(&e))?;
                let bytes = crate::analysis::family_container::wrap_as(
                    FAMILY_KIND,
                    &wire.premises_digest,
                    &bytes,
                )
                .map_err(|e| artifact_refusal(&MechanismRevisionArtifactError::from(e)))?;
                Ok(MechanismRevisionExport { bytes, premises_digest: wire.premises_digest })
            },
        )
    }
}

// ---------------------------------------------------------------------------- consume

/// Independently consume a `mechanism_revision_v1` artifact: recompute the premises digest,
/// rebuild the lineage with every version identity recomputed and replay the stacking weights
/// or the pooling and the stored query to identical bits.
///
/// The artifact does not carry the ledger. When `ledger` is supplied the independence rules
/// are checked against it again: the validation evidence of a stack against the fit,
/// selection and proposal evidence, and the pooled evidence of a pooling as pairwise
/// independent.
///
/// `expected_premises_digest` is the digest the consumer holds independently of the bytes.
///
/// # Errors
/// Corrupt bytes, a foreign artifact kind, a premises digest that is not the stored or the
/// retained one, a lineage that breaks a rule, weights or pooled mechanisms or a result that
/// does not replay, and a ledger that no longer admits the memberships.
pub fn consume_mechanism_revision_artifact(
    bytes: &[u8],
    expected_premises_digest: Option<&str>,
    ledger: Option<&EvidenceLedgerSession>,
    ctx: &ExecutionContext,
) -> Result<ConsumedMechanismRevision, Refusal> {
    check_cancelled(ctx)?;
    let encoding = crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)
        .map_err(|e| artifact_refusal(&MechanismRevisionArtifactError::from(e)))?;
    consume_revision_encoding(&encoding, expected_premises_digest, ledger, ctx)
}

fn consume_revision_encoding(
    bytes: &[u8],
    expected_premises_digest: Option<&str>,
    ledger: Option<&EvidenceLedgerSession>,
    ctx: &ExecutionContext,
) -> Result<ConsumedMechanismRevision, Refusal> {
    check_cancelled(ctx)?;
    let expected = MECHANISM_REVISION_ARTIFACT_FEATURE;
    if let Some(kind) = antecedent_design::inverse_query_artifact::recognised_artifact_kind(bytes)
        .filter(|kind| kind != expected)
    {
        return Err(Refusal::one(
            ExternalRefusal::new(
                antecedent_core::reason_code!("invalid_argument"),
                "consume",
                antecedent_core::reason_details::mechanism_revision::ARTIFACT_KIND_MISMATCH,
            )
            .with_offending(kind.clone())
            .with_expected(expected)
            .with_supplied(kind.clone())
            .with_remedy(antecedent_design::inverse_query_artifact::artifact_kind_remedy(&kind)),
        ));
    }
    let wire = MechanismRevisionArtifactWire::decode(bytes).map_err(|e| artifact_refusal(&e))?;
    let consumed = wire.consume(expected_premises_digest, ctx).map_err(|e| artifact_refusal(&e))?;
    if let Some(ledger) = ledger {
        match &wire.payload {
            RevisionPayloadWire::Stacked { .. } => {
                check_stacking_memberships(ledger.ledger(), &consumed.memberships)
                    .map_err(|r| from_contract(&r))?;
                // The validation evidence is also checked against every earlier step of the
                // lineage the artifact was made after.
                let steps: Vec<LineageStep> =
                    consumed.history.iter().cloned().map(LineageStep::new).collect();
                check_lineage_memberships(ledger.ledger(), &steps, &consumed.memberships)
                    .map_err(|r| from_contract(&r))?;
            }
            RevisionPayloadWire::Pooling { premises, .. } => {
                let version = |hex: &str| {
                    MechanismVersionId::from_hex(hex)
                        .and_then(|id| consumed.lineage.version(id).map(|v| (id, v)))
                        .ok_or_else(|| unbound(hex))
                };
                // The artifact keeps who owns which source, so the ledger is asked about the
                // members as the pooling was admitted, not about their union.
                let (parent_evidence, child_evidence) =
                    premises.member_evidence().map_err(|e| artifact_refusal(&e))?;
                let (parent_id, parent) = version(&premises.parent_version)?;
                let mut children = Vec::new();
                for (hex, evidence) in premises.child_versions.iter().zip(child_evidence) {
                    let (id, child) = version(hex)?;
                    children.push(PoolingMember {
                        version: id,
                        output: child.declaration.output.clone(),
                        evidence,
                    });
                }
                let parent = PoolingMember {
                    version: parent_id,
                    output: parent.declaration.output.clone(),
                    evidence: parent_evidence,
                };
                check_pooling_admission(
                    ledger.ledger(),
                    &parent,
                    &children,
                    &DeclaredExchangeability::Declared {
                        assumption_id: premises.assumption_id.clone(),
                    },
                )
                .map_err(|r| from_contract(&r))?;
            }
            RevisionPayloadWire::JointPooling { premises, .. } => {
                let evidence = premises.member_evidence().map_err(|e| artifact_refusal(&e))?;
                let versions = premises.versions().map_err(|e| artifact_refusal(&e))?;
                let mut members = Vec::new();
                for (vs, sources) in versions.iter().zip(evidence) {
                    let first = vs.first().copied().ok_or_else(|| unbound("a context"))?;
                    let version =
                        consumed.lineage.version(first).ok_or_else(|| unbound(first.to_hex()))?;
                    members.push(PoolingMember {
                        version: first,
                        output: version.declaration.output.clone(),
                        evidence: sources,
                    });
                }
                let parent = members.remove(0);
                check_pooling_admission(
                    ledger.ledger(),
                    &parent,
                    &members,
                    &DeclaredExchangeability::Declared {
                        assumption_id: premises.assumption_id.clone(),
                    },
                )
                .map_err(|r| from_contract(&r))?;
            }
        }
    }
    Ok(consumed)
}

/// [`consume_mechanism_revision_artifact`], admitting only the artifact the consumer retained:
/// the bytes bind to `retained` before they are read.
///
/// # Errors
/// As [`consume_mechanism_revision_artifact`], and `external_binding_mismatch` when the bytes
/// are not the retained artifact.
pub fn consume_mechanism_revision_artifact_expecting(
    bytes: &[u8],
    expected_premises_digest: Option<&str>,
    ledger: Option<&EvidenceLedgerSession>,
    ctx: &ExecutionContext,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
) -> Result<ConsumedMechanismRevision, Refusal> {
    let encoding =
        crate::analysis::family_container::unwrap_expecting(bytes, FAMILY_KIND, retained).map_err(
            |error| {
                refusal_of(
                    antecedent_core::reason_code!("external_binding_mismatch"),
                    "consume",
                    antecedent_core::reason_details::mechanism_revision::ARTIFACT_UNREPLAYABLE,
                    error.to_string(),
                )
            },
        )?;
    consume_revision_encoding(&encoding, expected_premises_digest, ledger, ctx)
}

// ---------------------------------------------------------------------------- verification

/// Classification of the claims of a scene against an earlier scene.
///
/// This is [`super::CompositionVerification`] for mechanism lineages: a claim is still valid,
/// to be recomputed or withdrawn, with its reasons in revision terms. A source of the evidence
/// ledger that was withdrawn withdraws the claims resting on the versions fitted on it, a
/// superseded, replaced or updated source asks for recomputation, and a claim identified from
/// the graph alone is never reached.
#[derive(Clone, Debug)]
pub struct RevisionVerification {
    revalidation: MechanismRevisionRevalidation,
}

impl RevisionVerification {
    /// Classify every claim of `current` against `previous`, reading the standing of the
    /// evidence sources from `ledger`.
    ///
    /// # Errors
    /// A scene whose claim graph does not build.
    pub fn verify(
        previous: &MechanismRevisionScene,
        current: &MechanismRevisionScene,
        ledger: &EvidenceLedgerSession,
    ) -> Result<Self, Refusal> {
        let revalidation =
            revalidate_mechanism_revision(previous, current, ledger.ledger(), &BTreeMap::new())
                .map_err(|e| from_one(&revision_graph_refusal(&e)))?;
        Ok(Self { revalidation })
    }

    /// The classification of every claim.
    #[must_use]
    pub const fn revalidation(&self) -> &MechanismRevisionRevalidation {
        &self.revalidation
    }

    /// The classification of the claim `key`.
    #[must_use]
    pub fn classify(&self, key: &str) -> Option<&RevisionClaimRevalidation> {
        self.revalidation.claim(key)
    }

    /// Identity of the classification.
    #[must_use]
    pub fn identity(&self) -> String {
        self.revalidation.identity().to_hex()
    }

    /// The claim `key` is still valid.
    ///
    /// # Errors
    /// A claim that is unknown, must be recomputed or is withdrawn, each with the reasons.
    pub fn require_valid(&self, key: &str) -> Result<(), Refusal> {
        let Some(claim) = self.revalidation.claim(key) else {
            return Err(unbound(key));
        };
        if claim.class == antecedent_contract::evidence_ledger::Revalidation::StillValid {
            return Ok(());
        }
        let reasons: Vec<&str> = claim
            .reasons
            .iter()
            .map(antecedent_contract::mechanism_revision::RevisionReason::as_str)
            .collect();
        Err(Refusal::one(
            ExternalRefusal::new(
                antecedent_core::reason_code!("claim_revalidation_required"),
                "revalidate",
                antecedent_core::reason_details::mechanism_revision::CLAIM_NOT_VALID,
            )
            .with_offending(key.to_owned())
            .with_supplied(format!("{}: {}", claim.class.as_str(), reasons.join(",")))
            .with_remedy("recompute the claim on the current mechanisms, or withdraw it"),
        ))
    }
}
