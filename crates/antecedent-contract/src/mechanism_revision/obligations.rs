//! Identification reuse across revisions, and the outcome of a revision with its
//! unresolved issues.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use antecedent_core::{CanonicalWriter, SemanticDigest};

use super::MechanismRevisionRefusal;
use super::classify::{RevisionClass, RevisionClassification, classify_revision};
use super::lineage::{MECHANISM_REVISION_VERSION, MechanismVersionId, RevisionContext, refuse};
use super::membership::{EvidenceRole, MembershipReport};
use crate::evidence_ledger::SourceId;
use crate::mechanism_composition::{
    AdmissionBasis, AdmissionCoordinate, MechanismCompositionPlan, MechanismDeclaration,
    TransportAdmission,
};

/// What a derivation's identification rests on besides its target: the admissions of
/// mechanisms from other populations and regimes (invariance assumptions and selection
/// diagrams), the target context, and every mechanism's context and parent coordinates.
///
/// Built from a checked [`MechanismCompositionPlan`]. Refitting a mechanism on new
/// evidence leaves the premises unchanged; specializing it, changing its parents or
/// changing an admission changes them.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MechanismPremises {
    target_population_id: String,
    target_regime_id: String,
    admissions: BTreeMap<(String, u8), BTreeSet<[u8; 32]>>,
    mechanisms: BTreeMap<String, MechanismPremise>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct MechanismPremise {
    population_id: String,
    regime_id: String,
    output: String,
    parents: BTreeSet<String>,
    latents: BTreeSet<(String, BTreeSet<String>)>,
}

fn coordinate_tag(coordinate: AdmissionCoordinate) -> u8 {
    match coordinate {
        AdmissionCoordinate::Population => 1,
        AdmissionCoordinate::Regime => 2,
    }
}

fn admission_digest(admission: &TransportAdmission) -> [u8; 32] {
    let mut w = CanonicalWriter::new("antecedent.mechanism_revision.admission");
    w.text(&admission.variable_id)
        .word(u64::from(coordinate_tag(admission.coordinate)))
        .text(&admission.source_id)
        .text(&admission.target_id);
    match &admission.basis {
        AdmissionBasis::SelectionDiagram { targets } => {
            let mut targets = targets.clone();
            targets.sort();
            targets.dedup();
            w.word(1).texts(&targets);
        }
        AdmissionBasis::DeclaredInvariance { assumption_id } => {
            w.word(2).text(assumption_id);
        }
    }
    w.finish()
}

impl MechanismPremises {
    /// The premises of a checked composition plan.
    #[must_use]
    pub fn from_plan(plan: &MechanismCompositionPlan) -> Self {
        let mut admissions: BTreeMap<(String, u8), BTreeSet<[u8; 32]>> = BTreeMap::new();
        for admission in &plan.admissions {
            admissions
                .entry((admission.variable_id.clone(), coordinate_tag(admission.coordinate)))
                .or_default()
                .insert(admission_digest(admission));
        }
        let mechanisms = plan
            .mechanisms
            .iter()
            .map(|m| {
                let latents = m
                    .latent_causes
                    .iter()
                    .map(|l| {
                        (l.latent_id.clone(), l.shared_with_variable_ids.iter().cloned().collect())
                    })
                    .collect();
                (
                    m.variable_id.clone(),
                    MechanismPremise {
                        population_id: m.population_id.clone(),
                        regime_id: m.regime_id.clone(),
                        output: m.semantic_identity.clone(),
                        parents: m.parents.iter().map(|p| p.semantic_identity.clone()).collect(),
                        latents,
                    },
                )
            })
            .collect();
        Self {
            target_population_id: plan.target_population_id.clone(),
            target_regime_id: plan.target_regime_id.clone(),
            admissions,
            mechanisms,
        }
    }

    /// The premises digest: canonical over the target context, the admissions and every
    /// mechanism's context, output and parent coordinates and shared latent causes.
    #[must_use]
    pub fn digest(&self) -> SemanticDigest {
        let mut w = CanonicalWriter::new("antecedent.mechanism_revision.premises");
        w.word(MECHANISM_REVISION_VERSION)
            .text(&self.target_population_id)
            .text(&self.target_regime_id)
            .word(self.admissions.len() as u64);
        for ((variable, coordinate), digests) in &self.admissions {
            w.text(variable)
                .word(u64::from(*coordinate))
                .digest_set(digests.iter().copied().collect());
        }
        w.word(self.mechanisms.len() as u64);
        for (variable, premise) in &self.mechanisms {
            w.text(variable)
                .text(&premise.population_id)
                .text(&premise.regime_id)
                .text(&premise.output)
                .word(premise.parents.len() as u64);
            for parent in &premise.parents {
                w.text(parent);
            }
            w.word(premise.latents.len() as u64);
            for (latent, peers) in &premise.latents {
                w.text(latent).word(peers.len() as u64);
                for peer in peers {
                    w.text(peer);
                }
            }
        }
        SemanticDigest::from_bytes(w.finish())
    }

    /// What differs from `next`, as typed obligations (sorted, distinct).
    #[must_use]
    pub fn differences(&self, next: &Self) -> Vec<IdentificationObligation> {
        let mut out: BTreeSet<IdentificationObligation> = BTreeSet::new();
        if self.target_population_id != next.target_population_id
            || self.target_regime_id != next.target_regime_id
        {
            out.insert(IdentificationObligation::TargetContextChanged);
        }
        let keys: BTreeSet<&(String, u8)> =
            self.admissions.keys().chain(next.admissions.keys()).collect();
        for key in keys {
            if self.admissions.get(key) != next.admissions.get(key) {
                out.insert(IdentificationObligation::InvarianceAdmissionChanged {
                    variable_id: key.0.clone(),
                });
            }
        }
        let variables: BTreeSet<&String> =
            self.mechanisms.keys().chain(next.mechanisms.keys()).collect();
        for variable in variables {
            let variable_id = variable.clone();
            match (self.mechanisms.get(variable), next.mechanisms.get(variable)) {
                (Some(a), Some(b)) => {
                    if a.population_id != b.population_id || a.regime_id != b.regime_id {
                        out.insert(IdentificationObligation::MechanismContextChanged {
                            variable_id: variable_id.clone(),
                        });
                    }
                    if a.parents != b.parents {
                        out.insert(IdentificationObligation::MechanismParentsChanged {
                            variable_id: variable_id.clone(),
                        });
                    }
                    if a.output != b.output
                        && a.population_id == b.population_id
                        && a.regime_id == b.regime_id
                    {
                        out.insert(IdentificationObligation::MechanismContextChanged {
                            variable_id: variable_id.clone(),
                        });
                    }
                    if a.latents != b.latents {
                        out.insert(IdentificationObligation::LatentCausesChanged { variable_id });
                    }
                }
                _ => {
                    out.insert(IdentificationObligation::MechanismSetChanged { variable_id });
                }
            }
        }
        out.into_iter().collect()
    }
}

/// What re-identifying a mechanism that replaces `previous` by `next` owes, named once for every
/// operation: another parent or conditioning set owes the parents, other shared latent causes
/// owe the latent causes, and another output, parent, population, regime or horizon coordinate
/// owes the context. A revision that only refits the numbers owes nothing.
#[must_use]
pub fn declaration_obligations(
    variable: &str,
    previous: &MechanismDeclaration,
    next: &MechanismDeclaration,
) -> Vec<IdentificationObligation> {
    fn parents(d: &MechanismDeclaration) -> BTreeSet<&str> {
        d.parents.iter().map(|p| p.variable_id.as_str()).collect()
    }
    fn conditioning(d: &MechanismDeclaration) -> BTreeSet<&str> {
        d.conditioning_variable_ids.iter().map(String::as_str).collect()
    }
    fn latents(d: &MechanismDeclaration) -> BTreeSet<(&str, BTreeSet<&str>)> {
        d.latent_causes
            .iter()
            .map(|l| {
                (
                    l.latent_id.as_str(),
                    l.shared_with_variable_ids.iter().map(String::as_str).collect(),
                )
            })
            .collect()
    }
    let variable_id = variable.to_owned();
    let mut out = BTreeSet::new();
    if parents(previous) != parents(next) || conditioning(previous) != conditioning(next) {
        out.insert(IdentificationObligation::MechanismParentsChanged {
            variable_id: variable_id.clone(),
        });
    }
    if latents(previous) != latents(next) {
        out.insert(IdentificationObligation::LatentCausesChanged {
            variable_id: variable_id.clone(),
        });
    }
    if classify_revision(previous, next).classes().iter().any(|c| {
        matches!(
            c,
            RevisionClass::Intervention
                | RevisionClass::Context
                | RevisionClass::Population
                | RevisionClass::Horizon
        )
    }) {
        out.insert(IdentificationObligation::MechanismContextChanged { variable_id });
    }
    out.into_iter().collect()
}

/// One thing that must be re-identified before an earlier derivation may be used again.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum IdentificationObligation {
    /// The identity of the target changed: the derivation answered another query.
    TargetChanged,
    /// The premises digest changed and the premises themselves were not compared.
    PremisesChanged,
    /// The target population or regime of the composition changed.
    TargetContextChanged,
    /// An invariance or selection admission of the variable's mechanism was added,
    /// removed or changed.
    InvarianceAdmissionChanged {
        /// The variable.
        variable_id: String,
    },
    /// The mechanism of the variable is fitted in another population or regime, or its
    /// output coordinate moved.
    MechanismContextChanged {
        /// The variable.
        variable_id: String,
    },
    /// The mechanism of the variable has another parent set or parent coordinates.
    MechanismParentsChanged {
        /// The variable.
        variable_id: String,
    },
    /// A mechanism was added or removed.
    MechanismSetChanged {
        /// The variable.
        variable_id: String,
    },
    /// The shared latent causes of the variable's mechanism changed.
    LatentCausesChanged {
        /// The variable.
        variable_id: String,
    },
}

impl IdentificationObligation {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::TargetChanged => "target_changed",
            Self::PremisesChanged => "premises_changed",
            Self::TargetContextChanged => "target_context_changed",
            Self::InvarianceAdmissionChanged { .. } => "invariance_admission_changed",
            Self::MechanismContextChanged { .. } => "mechanism_context_changed",
            Self::MechanismParentsChanged { .. } => "mechanism_parents_changed",
            Self::MechanismSetChanged { .. } => "mechanism_set_changed",
            Self::LatentCausesChanged { .. } => "latent_causes_changed",
        }
    }

    /// The variable the obligation is about, when it names one.
    #[must_use]
    pub fn variable_id(&self) -> Option<&str> {
        match self {
            Self::InvarianceAdmissionChanged { variable_id }
            | Self::MechanismContextChanged { variable_id }
            | Self::MechanismParentsChanged { variable_id }
            | Self::MechanismSetChanged { variable_id }
            | Self::LatentCausesChanged { variable_id } => Some(variable_id),
            Self::TargetChanged | Self::PremisesChanged | Self::TargetContextChanged => None,
        }
    }

    /// The typed refusal naming this obligation.
    #[must_use]
    pub fn refusal(&self) -> MechanismRevisionRefusal {
        let subject = self.variable_id().unwrap_or("derivation").to_owned();
        match self {
            Self::TargetChanged => refuse!(
                "claim_revalidation_required",
                REUSE_TARGET_CHANGED,
                subject,
                "identify the new target; the earlier derivation answered another query"
            ),
            Self::PremisesChanged | Self::TargetContextChanged => refuse!(
                "claim_revalidation_required",
                REUSE_PREMISES_CHANGED,
                subject,
                "identify under the current mechanism premises"
            ),
            Self::InvarianceAdmissionChanged { .. } => refuse!(
                "claim_revalidation_required",
                REUSE_INVARIANCE_CHANGED,
                subject,
                "identify under the current invariance and selection admissions"
            ),
            Self::MechanismContextChanged { .. } => refuse!(
                "claim_revalidation_required",
                REUSE_MECHANISM_CONTEXT_CHANGED,
                subject,
                "identify with the mechanism in its current population and regime"
            ),
            Self::MechanismParentsChanged { .. } => refuse!(
                "claim_revalidation_required",
                REUSE_MECHANISM_PARENTS_CHANGED,
                subject,
                "identify with the mechanism's current parent set"
            ),
            Self::MechanismSetChanged { .. } => refuse!(
                "claim_revalidation_required",
                REUSE_MECHANISM_SET_CHANGED,
                subject,
                "identify over the current set of mechanisms"
            ),
            Self::LatentCausesChanged { .. } => refuse!(
                "claim_revalidation_required",
                REUSE_LATENT_CAUSES_CHANGED,
                subject,
                "identify under the current shared latent causes"
            ),
        }
    }
}

/// Whether an earlier identification derivation may be used for a revised mechanism set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IdentificationReuse {
    /// The target identity and the mechanism premises are unchanged: the derivation
    /// holds. (The facade additionally validates the derivation against the target.)
    Reusable,
    /// The derivation is not reused; the obligations name what must be re-identified.
    RequiresReidentification {
        /// What changed, sorted and distinct; never empty.
        obligations: Vec<IdentificationObligation>,
    },
}

impl IdentificationReuse {
    /// Whether the derivation may be reused.
    #[must_use]
    pub const fn is_reusable(&self) -> bool {
        matches!(self, Self::Reusable)
    }

    /// The obligations; empty when the derivation is reusable.
    #[must_use]
    pub fn obligations(&self) -> &[IdentificationObligation] {
        match self {
            Self::Reusable => &[],
            Self::RequiresReidentification { obligations } => obligations,
        }
    }

    /// One typed refusal per obligation.
    #[must_use]
    pub fn refusals(&self) -> Vec<MechanismRevisionRefusal> {
        self.obligations().iter().map(IdentificationObligation::refusal).collect()
    }

    /// The derivation may be used.
    ///
    /// # Errors
    /// One refusal per obligation.
    pub fn require_reusable(&self) -> Result<(), Vec<MechanismRevisionRefusal>> {
        if self.is_reusable() { Ok(()) } else { Err(self.refusals()) }
    }

    fn from_obligations(mut obligations: Vec<IdentificationObligation>) -> Self {
        obligations.sort();
        obligations.dedup();
        if obligations.is_empty() {
            Self::Reusable
        } else {
            Self::RequiresReidentification { obligations }
        }
    }
}

/// The reuse rule on digests: a derivation is reusable if and only if the target
/// identity bytes and the mechanism premises digest are both unchanged.
///
/// With only digests the changed premises cannot be named: the obligation is
/// [`IdentificationObligation::PremisesChanged`]. Use [`IdentificationBasis::reuse_against`]
/// when both premises are held.
#[must_use]
pub fn check_identification_reuse(
    previous_target: &[u8],
    previous_premises: SemanticDigest,
    next_target: &[u8],
    next_premises: SemanticDigest,
) -> IdentificationReuse {
    let mut obligations = Vec::new();
    if previous_target != next_target {
        obligations.push(IdentificationObligation::TargetChanged);
    }
    if previous_premises != next_premises {
        obligations.push(IdentificationObligation::PremisesChanged);
    }
    IdentificationReuse::from_obligations(obligations)
}

/// The target identity and premises a derivation was made under.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IdentificationBasis {
    target_identity: [u8; 32],
    premises: MechanismPremises,
}

impl IdentificationBasis {
    /// A basis from the target identity bytes and the premises.
    #[must_use]
    pub fn new(target_identity: [u8; 32], premises: MechanismPremises) -> Self {
        Self { target_identity, premises }
    }

    /// The premises.
    #[must_use]
    pub const fn premises(&self) -> &MechanismPremises {
        &self.premises
    }

    /// Whether a derivation made under `self` may be used under `next`, naming each
    /// premise that changed.
    #[must_use]
    pub fn reuse_against(&self, next: &Self) -> IdentificationReuse {
        let mut obligations = self.premises.differences(&next.premises);
        if self.target_identity != next.target_identity {
            obligations.push(IdentificationObligation::TargetChanged);
        }
        if obligations.is_empty() && self.premises.digest() != next.premises.digest() {
            obligations.push(IdentificationObligation::PremisesChanged);
        }
        IdentificationReuse::from_obligations(obligations)
    }
}

/// A problem a revision leaves open. It stays in the outcome as data; it is never
/// dropped, defaulted or turned into a point value.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum UnresolvedRevisionIssue {
    /// The identification of a claim is open: the earlier derivation is not reused.
    OpenIdentification {
        /// What must be re-identified.
        obligations: Vec<IdentificationObligation>,
    },
    /// Confounding of the revised mechanism is unresolved.
    Confounding {
        /// The variable.
        variable_id: String,
        /// What is unresolved.
        detail: String,
    },
    /// A specialization lies outside the support or admission its context needs.
    UnsupportedSpecialization {
        /// The context.
        context: RevisionContext,
        /// Why it is unsupported.
        reason: String,
    },
    /// Two evidence roles overlap in a way the ledger cannot decide.
    EvidenceOverlap {
        /// The earlier role.
        first: EvidenceRole,
        /// The later role.
        second: EvidenceRole,
        /// The sources whose overlap is open.
        sources: Vec<SourceId>,
    },
    /// The revised mechanisms have no compatible joint parameter law.
    IncompatibleJointLaw {
        /// What is incompatible.
        detail: String,
    },
    /// A discovered edge the search did not settle: no revision is proposed for it.
    UnresolvedStructure {
        /// The edges, as `a--b`.
        edges: Vec<String>,
        /// Why the edge is not settled (`snake_case`).
        reason: String,
    },
}

impl UnresolvedRevisionIssue {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::OpenIdentification { .. } => "open_identification",
            Self::Confounding { .. } => "confounding",
            Self::UnsupportedSpecialization { .. } => "unsupported_specialization",
            Self::EvidenceOverlap { .. } => "evidence_overlap",
            Self::IncompatibleJointLaw { .. } => "incompatible_joint_law",
            Self::UnresolvedStructure { .. } => "unresolved_structure",
        }
    }

    /// The typed refusal for a caller that cannot proceed past the issue.
    #[must_use]
    pub fn refusal(&self) -> MechanismRevisionRefusal {
        match self {
            Self::OpenIdentification { obligations } => refuse!(
                "claim_revalidation_required",
                UNRESOLVED_OPEN_IDENTIFICATION,
                obligations
                    .iter()
                    .map(IdentificationObligation::as_str)
                    .collect::<Vec<_>>()
                    .join(","),
                "record a new identification derivation under the revised mechanisms"
            ),
            Self::Confounding { variable_id, .. } => refuse!(
                "mechanism_composition_incoherent",
                UNRESOLVED_CONFOUNDING,
                variable_id.clone(),
                "declare the shared latent cause, or adjust for the confounder"
            ),
            Self::UnsupportedSpecialization { context, .. } => refuse!(
                "claim_support_withdrawn",
                UNRESOLVED_UNSUPPORTED_SPECIALIZATION,
                format!("{}/{}", context.population_id, context.regime_id),
                "supply the admission or evidence the context needs, or retire the specialization"
            ),
            Self::EvidenceOverlap { first, second, .. } => refuse!(
                "evidence_double_counted",
                UNRESOLVED_EVIDENCE_OVERLAP,
                format!("{}|{}", first.as_str(), second.as_str()),
                "register row-level observations for both sources, or supply disjoint evidence"
            ),
            Self::IncompatibleJointLaw { detail } => refuse!(
                "joint_law_required",
                UNRESOLVED_INCOMPATIBLE_JOINT_LAW,
                detail.clone(),
                "supply an aligned joint parameter law over the revised mechanisms"
            ),
            Self::UnresolvedStructure { edges, .. } => refuse!(
                "claim_revalidation_required",
                UNRESOLVED_STRUCTURE,
                edges.join(","),
                "settle the edge with more evidence or a larger search; no revision is proposed from it"
            ),
        }
    }
}

/// The outcome of one revision: its classification, whether the earlier derivation is
/// reused, and every issue it leaves open.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RevisionOutcome {
    /// The version the revision created, when it created one.
    pub version: Option<MechanismVersionId>,
    /// How the revision is classified.
    pub classification: RevisionClassification,
    /// Whether the earlier identification derivation may be used.
    pub reuse: IdentificationReuse,
    /// Declared reuse and retired sources found among the evidence memberships.
    pub memberships: Option<MembershipReport>,
    /// Issues left open, sorted and distinct.
    pub unresolved: Vec<UnresolvedRevisionIssue>,
}

impl RevisionOutcome {
    /// Record one more open issue.
    #[must_use]
    pub fn with_issue(mut self, issue: UnresolvedRevisionIssue) -> Self {
        self.unresolved.push(issue);
        self.unresolved.sort();
        self.unresolved.dedup();
        self
    }

    /// Whether nothing is left open.
    #[must_use]
    pub fn is_settled(&self) -> bool {
        self.unresolved.is_empty()
    }

    /// One typed refusal per open issue.
    #[must_use]
    pub fn refusals(&self) -> Vec<MechanismRevisionRefusal> {
        self.unresolved.iter().map(UnresolvedRevisionIssue::refusal).collect()
    }
}

/// Assemble the outcome of a revision from `previous` to `next`.
///
/// An earlier derivation that is not reusable, or a classification that asks for
/// re-identification, leaves [`UnresolvedRevisionIssue::OpenIdentification`] open; the
/// overlaps the evidence check could not decide are carried over. Confounding, an
/// unsupported specialization and an incompatible joint law are found by other
/// checks; add them with [`RevisionOutcome::with_issue`].
#[must_use]
pub fn assess_revision(
    version: Option<MechanismVersionId>,
    previous: &MechanismDeclaration,
    next: &MechanismDeclaration,
    reuse: IdentificationReuse,
    memberships: Option<MembershipReport>,
) -> RevisionOutcome {
    let classification = super::classify::classify_revision(previous, next);
    let mut unresolved = Vec::new();
    let mut obligations = reuse.obligations().to_vec();
    if obligations.is_empty() && classification.requires_reidentification() {
        obligations.push(IdentificationObligation::PremisesChanged);
    }
    if !obligations.is_empty() {
        unresolved.push(UnresolvedRevisionIssue::OpenIdentification { obligations });
    }
    if let Some(report) = &memberships {
        unresolved.extend(report.unresolved().iter().cloned());
    }
    unresolved.sort();
    unresolved.dedup();
    RevisionOutcome { version, classification, reuse, memberships, unresolved }
}

#[cfg(test)]
mod identity_collection_review {
    use super::*;
    use crate::identity_laws::assert_injective;

    #[test]
    fn site_admission_target_set_and_basis_roles() {
        let mut cases = Vec::new();
        for mask in 0..4 {
            let mut targets: Vec<_> = ["x", "y"]
                .into_iter()
                .enumerate()
                .filter_map(|(i, v)| (mask & (1 << i) != 0).then_some(v))
                .collect();
            cases.push(targets.clone());
            targets.reverse();
            if let Some(first) = targets.first().copied() {
                targets.push(first);
            }
            cases.push(targets);
        }
        let make = |basis| TransportAdmission {
            variable_id: "m".into(),
            coordinate: AdmissionCoordinate::Population,
            source_id: "source".into(),
            target_id: "target".into(),
            basis,
        };
        assert_injective(
            &cases,
            |targets| {
                let mut out = targets.clone();
                out.sort_unstable();
                out.dedup();
                out
            },
            |targets| {
                Some(admission_digest(&make(AdmissionBasis::SelectionDiagram {
                    targets: targets.iter().map(|x| (*x).into()).collect(),
                })))
            },
        );
        let diagram =
            admission_digest(&make(AdmissionBasis::SelectionDiagram { targets: vec!["x".into()] }));
        let declared = admission_digest(&make(AdmissionBasis::DeclaredInvariance {
            assumption_id: "x".into(),
        }));
        assert_ne!(diagram, declared);
        let mut moved = make(AdmissionBasis::DeclaredInvariance { assumption_id: "x".into() });
        std::mem::swap(&mut moved.source_id, &mut moved.target_id);
        assert_ne!(declared, admission_digest(&moved));
    }

    #[test]
    fn site_mechanism_premises_keyed_roles_and_pairing() {
        let mut cases = Vec::new();
        for parent in [false, true] {
            for peer in [false, true] {
                for coordinate in [1_u8, 2] {
                    for swap in [false, true] {
                        for reverse in [false, true] {
                            cases.push((parent, peer, coordinate, swap, reverse));
                        }
                    }
                }
            }
        }
        assert_injective(
            &cases,
            |(parent, peer, coordinate, swap, _)| (*parent, *peer, *coordinate, *swap),
            |(parent, peer, coordinate, swap, reverse)| {
                let mut rows = vec![
                    ("a".to_owned(), if *swap { "B" } else { "A" }),
                    ("b".to_owned(), if *swap { "A" } else { "B" }),
                ];
                if *reverse {
                    rows.reverse();
                }
                let mechanisms = rows
                    .into_iter()
                    .map(|(key, output)| {
                        (
                            key,
                            MechanismPremise {
                                population_id: "pop".into(),
                                regime_id: "obs".into(),
                                output: output.into(),
                                parents: if *parent {
                                    ["p".into()].into_iter().collect()
                                } else {
                                    BTreeSet::new()
                                },
                                latents: [(
                                    "u".into(),
                                    if *peer {
                                        ["p".into()].into_iter().collect()
                                    } else {
                                        BTreeSet::new()
                                    },
                                )]
                                .into_iter()
                                .collect(),
                            },
                        )
                    })
                    .collect();
                let admissions = [(("a".into(), *coordinate), [[7_u8; 32]].into_iter().collect())]
                    .into_iter()
                    .collect();
                Some(
                    MechanismPremises {
                        target_population_id: "target".into(),
                        target_regime_id: "obs".into(),
                        admissions,
                        mechanisms,
                    }
                    .digest(),
                )
            },
        );
    }
}
