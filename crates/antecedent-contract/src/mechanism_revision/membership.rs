//! Evidence memberships of a revision: which ledger sources proposed, fitted, selected
//! and validated a mechanism, and whether the roles are independent where they must be.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use super::lineage::refuse;
use super::obligations::UnresolvedRevisionIssue;
use super::{MechanismRevisionRefusal, Refusals};
use crate::evidence_ledger::{
    EvidenceLedger, Lineage, Overlap, RefusalKind, RollingErrorOrigin, SourceId, SourceStatus,
};

/// The part evidence played in a revision.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum EvidenceRole {
    /// The evidence a structure or specialization was proposed from.
    Proposal,
    /// The evidence the parameters were fitted on.
    Fit,
    /// The evidence a choice among candidates was made on.
    Selection,
    /// Independently retained evidence the result was validated or weighted on.
    Validation,
}

impl EvidenceRole {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Proposal => "proposal",
            Self::Fit => "fit",
            Self::Selection => "selection",
            Self::Validation => "validation",
        }
    }
}

/// The ledger sources that stood behind one role of a revision.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EvidenceMembership {
    /// The role.
    pub role: EvidenceRole,
    /// The sources, as registered in the evidence ledger.
    pub sources: Vec<SourceId>,
    /// Whether the revision declares that this role reuses observations of another
    /// role other than validation. Validation never reuses: the declaration has no
    /// effect on it.
    pub declared_reuse: bool,
}

impl EvidenceMembership {
    /// A membership with no declared reuse.
    #[must_use]
    pub fn new(role: EvidenceRole, sources: impl IntoIterator<Item = SourceId>) -> Self {
        Self { role, sources: sources.into_iter().collect(), declared_reuse: false }
    }

    /// Declare that the role reuses observations of another role.
    #[must_use]
    pub fn with_declared_reuse(mut self) -> Self {
        self.declared_reuse = true;
        self
    }
}

/// A declared reuse of observations between two roles, as found in the ledger.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReuseRecord {
    /// The earlier role of the pair.
    pub first: EvidenceRole,
    /// The later role of the pair.
    pub second: EvidenceRole,
    /// A source of the first role.
    pub first_source: SourceId,
    /// A source of the second role.
    pub second_source: SourceId,
    /// Observations the two sources share; `None` when it is one source in both roles.
    pub shared: Option<u64>,
}

/// A source of a membership that is no longer active in the ledger.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RetiredMembershipSource {
    /// The role it served.
    pub role: EvidenceRole,
    /// The source.
    pub source: SourceId,
    /// `withdrawn`, `superseded`, `replaced` or `updated`.
    pub standing: &'static str,
}

/// What a passed membership check found: nothing here is a refusal, and nothing is
/// dropped.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MembershipReport {
    reuse: Vec<ReuseRecord>,
    retired: Vec<RetiredMembershipSource>,
    unresolved: Vec<UnresolvedRevisionIssue>,
}

impl MembershipReport {
    /// Declared reuse among proposal, fit and selection evidence.
    #[must_use]
    pub fn declared_reuse(&self) -> &[ReuseRecord] {
        &self.reuse
    }

    /// Sources that were withdrawn, superseded, replaced or updated after they were
    /// registered; results resting on them are not current.
    #[must_use]
    pub fn retired_sources(&self) -> &[RetiredMembershipSource] {
        &self.retired
    }

    /// Overlaps among proposal, fit and selection evidence the ledger cannot decide.
    #[must_use]
    pub fn unresolved(&self) -> &[UnresolvedRevisionIssue] {
        &self.unresolved
    }
}

fn standing(status: &SourceStatus) -> Option<&'static str> {
    match status {
        SourceStatus::Active => None,
        SourceStatus::Withdrawn { .. } => Some("withdrawn"),
        SourceStatus::Superseded { .. } => Some("superseded"),
        SourceStatus::Replaced { .. } => Some("replaced"),
        SourceStatus::Updated { .. } => Some("updated"),
    }
}

enum PairOverlap {
    Independent,
    Shared(Option<u64>),
    Unknown,
}

fn pair_overlap(ledger: &EvidenceLedger, a: SourceId, b: SourceId) -> PairOverlap {
    if a == b {
        return PairOverlap::Shared(None);
    }
    match ledger.overlap(a, b) {
        Ok(Overlap::Independent) => PairOverlap::Independent,
        Ok(Overlap::SharedObservations { shared }) => PairOverlap::Shared(Some(shared)),
        Ok(_) | Err(_) => PairOverlap::Unknown,
    }
}

fn shape_refusals(
    ledger: &EvidenceLedger,
    memberships: &[EvidenceMembership],
    report: &mut MembershipReport,
) -> Refusals {
    let mut refusals = Vec::new();
    let mut seen: BTreeSet<EvidenceRole> = BTreeSet::new();
    for membership in memberships {
        let role = membership.role.as_str();
        if !seen.insert(membership.role) {
            refusals.push(refuse!(
                "invalid_argument",
                MEMBERSHIP_ROLE_REPEATED,
                role,
                "list each role once with all its sources"
            ));
        }
        if membership.sources.is_empty() {
            refusals.push(refuse!(
                "invalid_argument",
                MEMBERSHIP_SOURCES_EMPTY,
                role,
                "name the ledger sources that served the role"
            ));
        }
        for source in &membership.sources {
            if ledger.source(*source).is_none() {
                refusals.push(refuse!(
                    "invalid_argument",
                    MEMBERSHIP_SOURCE_UNKNOWN,
                    format!("{role}:{source}"),
                    "register the source in the evidence ledger first"
                ));
            } else {
                // The ledger decides standing over the lineage closure: a source derived
                // from a lost source is lost with it.
                let lost = ledger
                    .loss_of(*source)
                    .and_then(|(member, _)| ledger.source(member))
                    .and_then(|member| standing(&member.status));
                if let Some(standing) = lost {
                    report.retired.push(RetiredMembershipSource {
                        role: membership.role,
                        source: *source,
                        standing,
                    });
                }
            }
        }
    }
    refusals
}

fn validation_refusal(other: EvidenceRole, subject: String) -> MechanismRevisionRefusal {
    match other {
        EvidenceRole::Fit => refuse!(
            "evidence_double_counted",
            MEMBERSHIP_VALIDATION_OVERLAPS_FIT,
            subject,
            "retain validation evidence disjoint from the fit"
        ),
        EvidenceRole::Selection => refuse!(
            "evidence_double_counted",
            MEMBERSHIP_VALIDATION_OVERLAPS_SELECTION,
            subject,
            "retain validation evidence disjoint from selection"
        ),
        _ => refuse!(
            "evidence_double_counted",
            MEMBERSHIP_VALIDATION_OVERLAPS_PROPOSAL,
            subject,
            "retain validation evidence the proposal never saw"
        ),
    }
}

fn rolling_origins(ledger: &EvidenceLedger, source: SourceId) -> Option<&[RollingErrorOrigin]> {
    match &ledger.source(source)?.declaration.lineage {
        Lineage::RollingErrors { origins, .. } => Some(origins),
        _ => None,
    }
}

fn held_out_validations<'a>(
    ledger: &'a EvidenceLedger,
    memberships: &[EvidenceMembership],
    historical: bool,
) -> Result<BTreeMap<SourceId, &'a [RollingErrorOrigin]>, Refusals> {
    let mut rolling = BTreeMap::new();
    let mut refusals = Vec::new();
    for id in memberships
        .iter()
        .filter(|m| m.role == EvidenceRole::Validation)
        .flat_map(|m| m.sources.iter().copied())
    {
        if rolling_origins(ledger, id).is_none() {
            continue;
        }
        match ledger.require_held_out_origins(id) {
            Ok(origins) => {
                rolling.insert(id, origins);
            }
            Err(error) => {
                let subject = format!("validation:{id}: {}", error.message);
                let refusal = match error.kind {
                    RefusalKind::DoubleCounted if historical => refuse!(
                        "evidence_double_counted", PROPOSAL_LINEAGE_OVERLAP, subject,
                        "retain validation evidence disjoint from the fit at each origin"
                    ),
                    RefusalKind::DoubleCounted => validation_refusal(EvidenceRole::Fit, subject),
                    _ => MechanismRevisionRefusal::new(
                        error.code,
                        antecedent_core::reason_details::mechanism_revision::MEMBERSHIP_VALIDATION_OVERLAP_UNKNOWN,
                        subject,
                        "register active training and test sources with row-level observations at each origin",
                    ),
                };
                refusals.push(refusal);
            }
        }
    }
    if refusals.is_empty() { Ok(rolling) } else { Err(refusals) }
}

fn validation_rows(
    source: SourceId,
    origins: Option<&[RollingErrorOrigin]>,
) -> impl Iterator<Item = SourceId> {
    std::iter::once(source)
        .filter(move |_| origins.is_none())
        .chain(origins.into_iter().flatten().map(|origin| origin.test))
}

/// Cross-role tests compare the observations scored by rolling validation, rather than the
/// union of training and test evidence that stands behind each residual.
fn validation_overlap(
    ledger: &EvidenceLedger,
    a: SourceId,
    b: SourceId,
    left: Option<&[RollingErrorOrigin]>,
    right: Option<&[RollingErrorOrigin]>,
) -> PairOverlap {
    if a == b {
        return PairOverlap::Shared(None);
    }
    let mut outcome = PairOverlap::Independent;
    for a in validation_rows(a, left) {
        for b in validation_rows(b, right) {
            match pair_overlap(ledger, a, b) {
                shared @ PairOverlap::Shared(_) => return shared,
                PairOverlap::Unknown => outcome = PairOverlap::Unknown,
                PairOverlap::Independent => {}
            }
        }
    }
    outcome
}

/// Check the evidence roles of a revision against the evidence ledger.
///
/// * validation evidence may share no observation with fit, selection or proposal
///   evidence. Rolling validation is checked against its own origin fits and its test rows
///   are checked against selection and proposal evidence. Unknown overlap is refused;
/// * proposal, fit and selection evidence may share observations only when the
///   revision declares the reuse (`declared_reuse` on either role of the pair); a
///   declared reuse is recorded in the report, an undeclared one is refused, and an
///   overlap that cannot be computed is surfaced as an unresolved
///   [`UnresolvedRevisionIssue::EvidenceOverlap`];
/// * a source that was withdrawn, superseded, replaced or updated is surfaced in the
///   report.
///
/// # Errors
/// Every refusal found: a repeated or empty role, a source the ledger does not hold,
/// a validation overlap, an undeclared reuse.
pub fn check_memberships(
    ledger: &EvidenceLedger,
    memberships: &[EvidenceMembership],
) -> Result<MembershipReport, Refusals> {
    let mut report = MembershipReport::default();
    let mut refusals = shape_refusals(ledger, memberships, &mut report);
    if !refusals.is_empty() {
        return Err(refusals);
    }
    let rolling = held_out_validations(ledger, memberships, false)?;
    let mut ordered: Vec<&EvidenceMembership> = memberships.iter().collect();
    ordered.sort_by_key(|m| m.role);
    for (position, first) in ordered.iter().enumerate() {
        for second in &ordered[position + 1..] {
            let validation =
                second.role == EvidenceRole::Validation || first.role == EvidenceRole::Validation;
            let declared = first.declared_reuse || second.declared_reuse;
            for a in &first.sources {
                for b in &second.sources {
                    let subject =
                        format!("{}:{a}|{}:{b}", first.role.as_str(), second.role.as_str());
                    let left = (first.role == EvidenceRole::Validation)
                        .then(|| rolling.get(a).copied())
                        .flatten();
                    let right = (second.role == EvidenceRole::Validation)
                        .then(|| rolling.get(b).copied())
                        .flatten();
                    // The declared training source at each origin is authoritative for
                    // validation against fit. Reusing the validation source itself as fit
                    // still shares the observations scored by that source.
                    if a != b
                        && ((first.role == EvidenceRole::Fit && right.is_some())
                            || (second.role == EvidenceRole::Fit && left.is_some()))
                    {
                        continue;
                    }
                    match validation_overlap(ledger, *a, *b, left, right) {
                        PairOverlap::Independent => {}
                        PairOverlap::Shared(_) if validation => {
                            let other =
                                if first.role == EvidenceRole::Validation { second.role } else { first.role };
                            refusals.push(validation_refusal(other, subject));
                        }
                        PairOverlap::Unknown if validation => refusals.push(refuse!(
                            "evidence_overlap_unknown",
                            MEMBERSHIP_VALIDATION_OVERLAP_UNKNOWN,
                            subject,
                            "register both sources with row-level observations, or retain validation evidence that provably does not overlap"
                        )),
                        PairOverlap::Shared(shared) if declared => report.reuse.push(ReuseRecord {
                            first: first.role,
                            second: second.role,
                            first_source: *a,
                            second_source: *b,
                            shared,
                        }),
                        PairOverlap::Shared(_) => refusals.push(refuse!(
                            "evidence_double_counted",
                            MEMBERSHIP_UNDECLARED_REUSE,
                            subject,
                            "declare the reuse on the membership, or supply disjoint evidence"
                        )),
                        PairOverlap::Unknown => {
                            report.unresolved.push(UnresolvedRevisionIssue::EvidenceOverlap {
                                first: first.role,
                                second: second.role,
                                sources: vec![*a, *b],
                            });
                        }
                    }
                }
            }
        }
    }
    if refusals.is_empty() { Ok(report) } else { Err(refusals) }
}

/// [`check_memberships`] for a route that selects or weights by validation: validation
/// evidence must be declared and non-empty.
///
/// # Errors
/// A missing or empty validation role, and every refusal of [`check_memberships`].
pub fn check_stacking_memberships(
    ledger: &EvidenceLedger,
    memberships: &[EvidenceMembership],
) -> Result<MembershipReport, Refusals> {
    let validated =
        memberships.iter().any(|m| m.role == EvidenceRole::Validation && !m.sources.is_empty());
    if !validated {
        return Err(vec![refuse!(
            "invalid_argument",
            MEMBERSHIP_VALIDATION_MISSING,
            "validation",
            "retain validation evidence disjoint from fit and selection and declare it"
        )]);
    }
    check_memberships(ledger, memberships)
}

/// The evidence roles of one earlier step of a lineage.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LineageStep {
    /// The roles and sources the step recorded.
    pub memberships: Vec<EvidenceMembership>,
}

impl LineageStep {
    /// A step with the given memberships.
    #[must_use]
    pub fn new(memberships: impl IntoIterator<Item = EvidenceMembership>) -> Self {
        Self { memberships: memberships.into_iter().collect() }
    }
}

/// Check the validation evidence of a later step against every role of every earlier step.
///
/// An observation that served in any role of an earlier step (proposal, fit, selection or
/// validation) is refused as validation evidence of `next`. For rolling validation, compare
/// each test set with its own training source. Earlier fits that are absent from the rolling
/// declaration and earlier proposal, selection and validation observations are still checked.
/// A rolling source in an earlier validation role contributes its test observations. Unknown overlap is refused. The within-step rule of
/// [`check_memberships`] governs proposal, fit and selection roles of `next`.
///
/// # Errors
/// One refusal per validation source that shares observations with, or cannot be shown
/// independent of, a source of an earlier step.
pub fn check_lineage_memberships(
    ledger: &EvidenceLedger,
    history: &[LineageStep],
    next: &[EvidenceMembership],
) -> Result<(), Refusals> {
    let rolling = held_out_validations(ledger, next, true)?;
    let mut refusals = Vec::new();
    for later in next.iter().filter(|m| m.role == EvidenceRole::Validation) {
        for b in &later.sources {
            let right = rolling.get(b).copied();
            for step in history {
                for earlier in &step.memberships {
                    for a in &earlier.sources {
                        if a != b
                            && earlier.role == EvidenceRole::Fit
                            && right.is_some_and(|origins| {
                                origins.iter().any(|origin| origin.training == *a)
                            })
                        {
                            continue;
                        }
                        let left = (earlier.role == EvidenceRole::Validation)
                            .then(|| rolling_origins(ledger, *a))
                            .flatten();
                        let subject = format!("{}:{a}|validation:{b}", earlier.role.as_str());
                        match validation_overlap(ledger, *a, *b, left, right) {
                            PairOverlap::Independent => {}
                            PairOverlap::Shared(_) => refusals.push(refuse!(
                                "evidence_double_counted",
                                PROPOSAL_LINEAGE_OVERLAP,
                                subject,
                                "validate on observations no earlier step of the lineage used in any role"
                            )),
                            PairOverlap::Unknown => refusals.push(refuse!(
                                "evidence_overlap_unknown",
                                MEMBERSHIP_VALIDATION_OVERLAP_UNKNOWN,
                                subject,
                                "register both sources with row-level observations, or retain validation evidence that provably does not overlap"
                            )),
                        }
                    }
                }
            }
        }
    }
    if refusals.is_empty() { Ok(()) } else { Err(refusals) }
}
