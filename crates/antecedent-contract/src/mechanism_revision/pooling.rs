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
    let mut sources: Vec<SourceId> =
        std::iter::once(parent).chain(children).flat_map(|m| m.evidence.iter().copied()).collect();
    sources.sort();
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
    let mut children: Vec<MechanismVersionId> = children.iter().map(|c| c.version).collect();
    children.sort();
    Ok(PoolingAdmission { parent: parent.version, children, evidence: sources, assumption_id })
}
