//! The admission gate for partial pooling between a parent mechanism and its contextual
//! specializations.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_core::{CanonicalWriter, SemanticDigest};

use super::lineage::{MECHANISM_REVISION_VERSION, MechanismVersionId, refuse};
use super::{MechanismRevisionRefusal, Refusals};
use crate::evidence_ledger::{
    CombinationRequest, EvidenceLedger, PoolingDependence, RefusalKind, SourceId,
    SynthesisOperation,
};
use crate::quantity::ScientificQuantity;

/// What is declared about the exchangeability of the specializations around their
/// parent.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Exchangeability {
    /// Nothing declared: no pooling is admitted.
    Undeclared,
    /// The specializations are declared exchangeable draws around the parent, under a
    /// named assumption.
    Declared {
        /// Identity of the assumption statement; never blank.
        assumption_id: String,
    },
}

/// One mechanism version taking part in a pooling.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PoolingMember {
    /// The version.
    pub version: MechanismVersionId,
    /// Its output coordinate.
    pub output: ScientificQuantity,
    /// The ledger sources its fit rests on.
    pub evidence: Vec<SourceId>,
}

/// A pooling the gate admitted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PoolingAdmission {
    /// The parent version.
    pub parent: MechanismVersionId,
    /// The specializations, sorted.
    pub children: Vec<MechanismVersionId>,
    /// Every source pooled, sorted.
    pub evidence: Vec<SourceId>,
    /// The declared exchangeability assumption.
    pub assumption_id: String,
}

impl PoolingAdmission {
    /// Canonical identity of the admission.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut w = CanonicalWriter::new("antecedent.mechanism_revision.pooling");
        w.word(MECHANISM_REVISION_VERSION)
            .bytes(self.parent.as_bytes())
            .digest_set(self.children.iter().map(|c| *c.as_bytes()).collect())
            .digest_set(self.evidence.iter().map(|s| *s.digest().as_bytes()).collect())
            .text(&self.assumption_id);
        SemanticDigest::from_bytes(w.finish())
    }
}

/// Whether a parent and its contextual specializations may be partially pooled.
///
/// Admitted only when
///
/// * exchangeability is declared under a non-blank assumption;
/// * there is at least one specialization, and no version is listed twice;
/// * every specialization is the parent's quantity in another population or regime (the
///   other coordinates agree);
/// * the evidence ledger admits a combination of all the pooled sources as pairwise
///   independent: the observations of the parent and the specializations are disjoint,
///   known, and every source is active. The check runs on a copy of the ledger; the
///   ledger given is not changed.
///
/// # Errors
/// Every refusal found.
pub fn check_pooling_admission(
    ledger: &EvidenceLedger,
    parent: &PoolingMember,
    children: &[PoolingMember],
    exchangeability: &Exchangeability,
) -> Result<PoolingAdmission, Refusals> {
    let mut refusals: Vec<MechanismRevisionRefusal> = Vec::new();
    let assumption_id = match exchangeability {
        Exchangeability::Declared { assumption_id } if !assumption_id.trim().is_empty() => {
            assumption_id.clone()
        }
        _ => {
            refusals.push(refuse!(
                "mechanism_composition_incoherent",
                POOLING_EXCHANGEABILITY_UNDECLARED,
                parent.version.to_hex(),
                "declare under a named assumption that the specializations are exchangeable around the parent"
            ));
            String::new()
        }
    };
    if children.is_empty() {
        refusals.push(refuse!(
            "invalid_argument",
            POOLING_NO_CHILDREN,
            parent.version.to_hex(),
            "name the specializations to pool with the parent"
        ));
    }
    let mut seen: BTreeSet<MechanismVersionId> = BTreeSet::new();
    for member in std::iter::once(parent).chain(children) {
        if !seen.insert(member.version) {
            refusals.push(refuse!(
                "invalid_argument",
                POOLING_MEMBER_REPEATED,
                member.version.to_hex(),
                "list each version once"
            ));
        }
    }
    for child in children {
        let mut moved = child.output.clone();
        moved.population_id.clone_from(&parent.output.population_id);
        moved.regime_id.clone_from(&parent.output.regime_id);
        if parent.output.require_same_coordinate(&moved).is_err() {
            refusals.push(refuse!(
                "quantity_semantics_mismatch",
                POOLING_COORDINATE_MISMATCH,
                child.version.to_hex(),
                "pool only contexts of one quantity"
            ));
        }
    }
    let sources: Vec<SourceId> = antecedent_core::canonical_order::multiset(
        std::iter::once(parent).chain(children).flat_map(|m| m.evidence.iter().copied()).collect(),
    );
    if refusals.is_empty() {
        let mut scratch = ledger.clone();
        let request = CombinationRequest {
            label: "mechanism_partial_pooling".to_owned(),
            operation: SynthesisOperation::StatisticalPooling {
                sources: sources.clone(),
                dependence: PoolingDependence::Independent,
            },
            replaces: None,
        };
        if let Err(error) = scratch.combine(request) {
            let subject =
                error.sources.iter().map(ToString::to_string).collect::<Vec<_>>().join("|");
            let subject = if subject.is_empty() { parent.version.to_hex() } else { subject };
            refusals.push(match error.kind {
                RefusalKind::DoubleCounted => refuse!(
                    "evidence_double_counted",
                    POOLING_EVIDENCE_DOUBLE_COUNTED,
                    subject,
                    "fit the parent and the specializations on disjoint evidence, or declare a covariance"
                ),
                RefusalKind::OverlapUnknown => refuse!(
                    "evidence_overlap_unknown",
                    POOLING_EVIDENCE_OVERLAP_UNKNOWN,
                    subject,
                    "register row-level observations for every pooled source"
                ),
                RefusalKind::SourceRetired => refuse!(
                    "evidence_source_withdrawn",
                    POOLING_SOURCE_RETIRED,
                    subject,
                    "refit on the successor of the retired source"
                ),
                _ => refuse!(
                    "invalid_argument",
                    POOLING_LEDGER_REFUSED,
                    subject,
                    "pool at least two registered sources the ledger holds"
                )
                .with_supplied(error.message.clone()),
            });
        }
    }
    if !refusals.is_empty() {
        return Err(refusals);
    }
    let children: Vec<MechanismVersionId> =
        antecedent_core::canonical_order::multiset(children.iter().map(|c| c.version).collect());
    Ok(PoolingAdmission { parent: parent.version, children, evidence: sources, assumption_id })
}

// ------------------------------------------------------------------------ joint pooling

/// One parameter coordinate of a joint pooling: the output variable of a mechanism and one
/// parameter term of it (`"intercept"` or `"coefficient:<parent>"`). The coordinates of a joint
/// pooling are an ordered list of these; the order is part of the pooling's identity.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct JointPoolingCoordinate {
    /// Output variable of the mechanism that owns the parameter.
    pub variable: String,
    /// The parameter term.
    pub term: String,
}

/// How the between-context covariance of a joint pooling is obtained. The three are different
/// scientific claims and are never substituted for one another.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JointBetweenKind {
    /// A covariance the analyst declares; the pooled posterior is exact given it.
    Fixed,
    /// A diagonal plug-in estimated coordinate by coordinate; no coverage is claimed for it.
    EstimatedDiagonal,
}

/// What is declared about the dependence between the evidence of the contexts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum JointEvidenceDependence {
    /// The contexts' estimates are independent given their parameters, which is what the
    /// ledger's pairwise-independent admission establishes.
    Independent,
    /// The contexts' evidence is declared dependent; the pooling likelihood does not represent
    /// it, so the pooling is refused.
    Declared {
        /// What the dependence is.
        description: String,
    },
}

/// One context of a joint pooling: a version of every pooled variable in one population or
/// regime.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JointPoolingMember {
    /// The versions, one per pooled variable.
    pub versions: Vec<MechanismVersionId>,
    /// The output quantity of each version, aligned with [`Self::versions`].
    pub outputs: Vec<ScientificQuantity>,
    /// The ledger sources the context's fit rests on (a source behind several of its versions is
    /// the context's own evidence and counts once).
    pub evidence: Vec<SourceId>,
    /// The coordinates the context's versions supply.
    pub coordinates: Vec<JointPoolingCoordinate>,
    /// Whether the within-context covariance of the context is declared (supplied, or derived
    /// with its cross-variable blocks or a justified independence).
    pub within_declared: bool,
    /// What is declared about the dependence of this context's evidence on the others'.
    pub dependence: JointEvidenceDependence,
}

/// What a joint pooling declares beyond the parent/specialization structure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JointPoolingDeclaration {
    /// The ordered coordinates.
    pub coordinates: Vec<JointPoolingCoordinate>,
    /// How the between-context covariance is obtained.
    pub between: JointBetweenKind,
    /// Identity of the declared between-context covariance (blank only for an estimated one).
    pub covariance_id: String,
}

/// A joint pooling the gate admitted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JointPoolingAdmission {
    /// What the ledger admission granted (parent and specializations by their first version).
    pub admission: PoolingAdmission,
    /// The ordered coordinates.
    pub coordinates: Vec<JointPoolingCoordinate>,
    /// How the between-context covariance is obtained.
    pub between: JointBetweenKind,
    /// Identity of the declared between-context covariance.
    pub covariance_id: String,
    /// Every version of every member, parent first, in the order given.
    pub versions: Vec<Vec<MechanismVersionId>>,
}

impl JointPoolingAdmission {
    /// Canonical identity of the admission. The order of the coordinates and of the members is
    /// part of it.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut w = CanonicalWriter::new("antecedent.mechanism_revision.joint_pooling");
        w.word(MECHANISM_REVISION_VERSION)
            .bytes(self.admission.identity().as_bytes())
            .text(&self.covariance_id)
            .word(match self.between {
                JointBetweenKind::Fixed => 0,
                JointBetweenKind::EstimatedDiagonal => 1,
            })
            .word(self.coordinates.len() as u64);
        for coordinate in &self.coordinates {
            w.text(&coordinate.variable).text(&coordinate.term);
        }
        w.word(self.versions.len() as u64);
        for member in &self.versions {
            w.word(member.len() as u64);
            for version in member {
                w.bytes(version.as_bytes());
            }
        }
        SemanticDigest::from_bytes(w.finish())
    }
}

/// Whether a parent and its contextual specializations may be pooled jointly.
///
/// Every condition of [`check_pooling_admission`] holds unchanged (it is run on the first
/// version of every member and on the members' evidence, each source once per member). In
/// addition the gate requires:
///
/// * a between-context covariance that is represented (fixed, or an estimated diagonal) and, for
///   a fixed one, a named covariance declaration;
/// * non-empty, distinct coordinates that every member supplies exactly, whatever the order of
///   its versions;
/// * every variable of the parent present in every specialization as the same quantity in
///   another population or regime;
/// * a within-context covariance declared for every member;
/// * contexts whose evidence is declared independent.
///
/// # Errors
/// Every refusal found.
#[allow(
    clippy::too_many_lines,
    reason = "the gate lists its conditions in order, each with its refusal"
)]
pub fn check_joint_pooling_admission(
    ledger: &EvidenceLedger,
    parent: &JointPoolingMember,
    children: &[JointPoolingMember],
    exchangeability: &Exchangeability,
    declaration: &JointPoolingDeclaration,
) -> Result<JointPoolingAdmission, Refusals> {
    let mut refusals: Vec<MechanismRevisionRefusal> = Vec::new();
    let subject = parent.versions.first().map_or_else(String::new, MechanismVersionId::to_hex);
    match declaration.between {
        JointBetweenKind::Fixed if declaration.covariance_id.trim().is_empty() => {
            refusals.push(refuse!(
                "joint_law_required",
                JOINT_POOLING_COVARIANCE_MISSING,
                subject.clone(),
                "name the declared between-context covariance"
            ));
        }
        _ => {}
    }
    let declared: BTreeSet<&JointPoolingCoordinate> = declaration.coordinates.iter().collect();
    if declaration.coordinates.is_empty() || declared.len() != declaration.coordinates.len() {
        refusals.push(refuse!(
            "quantity_semantics_mismatch",
            JOINT_POOLING_COORDINATES_INCOMPATIBLE,
            subject.clone(),
            "declare each coordinate once, covering every parameter of every pooled mechanism"
        ));
    }
    let mut versions_seen: BTreeSet<MechanismVersionId> = BTreeSet::new();
    for member in std::iter::once(parent).chain(children) {
        let member_subject =
            member.versions.first().map_or_else(String::new, MechanismVersionId::to_hex);
        if member.versions.is_empty() || member.versions.len() != member.outputs.len() {
            refusals.push(refuse!(
                "invalid_argument",
                POOLING_NO_CHILDREN,
                member_subject.clone(),
                "name one version and one output quantity for each pooled variable of the context"
            ));
            continue;
        }
        let supplied: BTreeSet<&JointPoolingCoordinate> = member.coordinates.iter().collect();
        if supplied != declared || supplied.len() != member.coordinates.len() {
            refusals.push(refuse!(
                "quantity_semantics_mismatch",
                JOINT_POOLING_COORDINATES_INCOMPATIBLE,
                member_subject.clone(),
                "give every context the same coordinates: each intercept and coefficient of each pooled mechanism"
            ));
        }
        for (position, version) in member.versions.iter().enumerate() {
            // The first version of a member is checked by the scalar gate below.
            if position > 0 && !versions_seen.insert(*version) {
                refusals.push(refuse!(
                    "invalid_argument",
                    POOLING_MEMBER_REPEATED,
                    version.to_hex(),
                    "list each version once"
                ));
            }
        }
        if !member.within_declared {
            refusals.push(refuse!(
                "joint_law_required",
                JOINT_POOLING_COVARIANCE_MISSING,
                member_subject.clone(),
                "supply the within-context covariance, or its cross-variable blocks or a justified independence"
            ));
        }
        if let JointEvidenceDependence::Declared { description } = &member.dependence {
            refusals.push(
                refuse!(
                    "evidence_double_counted",
                    JOINT_POOLING_DEPENDENCE_UNSUPPORTED,
                    member_subject,
                    "pool contexts fitted on independent evidence"
                )
                .with_supplied(description.clone()),
            );
        }
    }
    // Every other variable of the parent is the same quantity in each specialization, moved to
    // another population or regime.
    for child in children {
        let child_subject =
            child.versions.first().map_or_else(String::new, MechanismVersionId::to_hex);
        for output in parent.outputs.iter().skip(1) {
            let matched = child.outputs.iter().find(|o| o.variable_id == output.variable_id);
            let compatible = matched.is_some_and(|candidate| {
                let mut moved = candidate.clone();
                moved.population_id.clone_from(&output.population_id);
                moved.regime_id.clone_from(&output.regime_id);
                output.require_same_coordinate(&moved).is_ok()
            });
            if !compatible {
                refusals.push(refuse!(
                    "quantity_semantics_mismatch",
                    POOLING_COORDINATE_MISMATCH,
                    child_subject.clone(),
                    "pool only contexts of one quantity"
                ));
            }
        }
        if child.outputs.len() != parent.outputs.len() {
            refusals.push(refuse!(
                "quantity_semantics_mismatch",
                JOINT_POOLING_COORDINATES_INCOMPATIBLE,
                child_subject,
                "pool the same variables in every context"
            ));
        }
    }
    let scalar = |member: &JointPoolingMember| {
        let evidence = antecedent_core::canonical_order::set(member.evidence.clone());
        PoolingMember {
            version: member.versions.first().copied().unwrap_or(parent.versions[0]),
            output: member.outputs.first().cloned().unwrap_or_else(|| parent.outputs[0].clone()),
            evidence,
        }
    };
    let admission = if parent.versions.is_empty() || parent.outputs.is_empty() {
        None
    } else {
        let scalar_children: Vec<PoolingMember> = children.iter().map(scalar).collect();
        match check_pooling_admission(ledger, &scalar(parent), &scalar_children, exchangeability) {
            Ok(admission) => Some(admission),
            Err(found) => {
                refusals.extend(found);
                None
            }
        }
    };
    match admission {
        Some(admission) if refusals.is_empty() => Ok(JointPoolingAdmission {
            admission,
            coordinates: declaration.coordinates.clone(),
            between: declaration.between,
            covariance_id: declaration.covariance_id.clone(),
            versions: std::iter::once(parent).chain(children).map(|m| m.versions.clone()).collect(),
        }),
        _ => Err(refusals),
    }
}

#[cfg(test)]
mod identity_collection_review {
    use super::*;
    use crate::identity_laws::assert_injective;

    #[test]
    fn site_joint_pooling_ordered_coordinates_and_member_versions() {
        let version = |n| MechanismVersionId::from_digest(SemanticDigest::from_bytes([n; 32]));
        let coords = [
            JointPoolingCoordinate { variable: "x".into(), term: "a".into() },
            JointPoolingCoordinate { variable: "y".into(), term: "b".into() },
        ];
        let mut cases = Vec::new();
        for c in 0..2 {
            for m in 0..2 {
                for v in 0..2 {
                    for b in 0..2 {
                        let mut coordinates = coords.to_vec();
                        if c == 1 {
                            coordinates.reverse();
                        }
                        let mut versions =
                            vec![vec![version(1), version(2)], vec![version(3), version(4)]];
                        if m == 1 {
                            versions.reverse();
                        }
                        if v == 1 {
                            versions[0].reverse();
                        }
                        cases.push((
                            (c, m, v, b),
                            JointPoolingAdmission {
                                admission: PoolingAdmission {
                                    parent: version(5),
                                    children: vec![version(6)],
                                    evidence: vec![],
                                    assumption_id: "a".into(),
                                },
                                coordinates,
                                between: if b == 0 {
                                    JointBetweenKind::Fixed
                                } else {
                                    JointBetweenKind::EstimatedDiagonal
                                },
                                covariance_id: "cov".into(),
                                versions,
                            },
                        ));
                    }
                }
            }
        }
        assert_injective(&cases, |(key, _)| *key, |(_, value)| Some(value.identity()));
    }
}
