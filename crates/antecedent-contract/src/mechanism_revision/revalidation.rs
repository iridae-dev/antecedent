//! Revalidation of dependent claims after a change of a mechanism lineage.
//!
//! This is the claim-graph mapping of [`crate::transport_revalidation`] applied to
//! mechanism versions. The graph and its classification rules of
//! [`crate::composition_verification`] are not changed; this module fixes how lineage
//! objects map onto nodes, edges and effects, and names the reasons in revision terms.
//!
//! The mapping:
//!
//! * every version of the lineage is a node of kind
//!   [`NodeKind::MechanismRevision`], identified by its [`MechanismVersionId`]; a
//!   version depends on the ledger source of its evidence by an evidence dependency;
//! * a model-conditional claim depends on each version it rests on by a model-version
//!   dependency, and on the same version by a structural-derivation dependency when it
//!   carries an identification derivation; a graph-identified claim depends on no
//!   version, so no revision reaches it;
//! * a claim depends on the claims it rests on.
//!
//! Classification:
//!
//! * `recompute`: a version a claim rests on was superseded, a source of its evidence
//!   was superseded, replaced or updated, a claim now rests on another version under an
//!   unchanged derivation that the revision does not invalidate, or the claim's own
//!   numbers changed;
//! * `withdrawn`: a version a claim rests on was retired, a source of its evidence was
//!   withdrawn, or the claim moved to a revision that changed the target, a context,
//!   the population, the horizon or the structure without supplying a new
//!   identification derivation;
//! * `still_valid`: nothing it rests on changed.
//!
//! Revalidation never edits a scene: it compares two and reports, so a withdrawn claim
//! leaves the earlier numbers untouched.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use antecedent_core::{CanonicalWriter, SemanticDigest};

use super::MechanismRevisionRefusal;
use super::classify::classify_revision;
use super::lineage::{
    MECHANISM_REVISION_VERSION, MechanismLineage, MechanismVersionId, RevisionRoute, VersionStatus,
    coordinate_digest, refuse,
};
use crate::composition_verification::{
    CompositionGraph, CompositionNode, DependencyKind, GraphError, GraphRevalidation, NodeKind,
    NumericalCause, ObservedEffect, PriorAuthority, SupportStanding, WithdrawalKind, revalidate,
};
use crate::evidence_ledger::{EvidenceLedger, Loss, Revalidation, SourceId, SourceStatus};

const CLAIM_PREFIX: &str = "claim:";
const MECHANISM_PREFIX: &str = "mechanism:";
const SOURCE_PREFIX: &str = "source:";
const REIDENTIFICATION_CAUSE: &str = "requires_reidentification";
const STRUCTURE_KEY: &str = "structure:declared";

/// What a claim of a scene is.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum RevisionClaimKind {
    /// A reported result.
    Result,
    /// A decision resting on claims.
    Decision,
}

/// One claim and what it rests on in a mechanism lineage.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RevisionClaim {
    /// Stable key, unique among claims.
    pub key: String,
    /// What it is.
    pub kind: RevisionClaimKind,
    /// Content identity of its numbers and declarations.
    pub identity: SemanticDigest,
    /// Identity of its identification derivation, when it carries one.
    pub derivation: Option<SemanticDigest>,
    /// Identity of the quantity coordinate it answers.
    pub quantity: SemanticDigest,
    /// Whether its identification rests on the mechanisms.
    pub route: RevisionRoute,
    /// The mechanism versions it rests on. Ignored for a graph-identified claim.
    pub versions: Vec<MechanismVersionId>,
    /// Keys of the claims it rests on.
    pub rests_on: Vec<String>,
    /// Its own coordinates outside the support, if any.
    pub support: SupportStanding,
}

impl RevisionClaim {
    /// A supported claim with no derivation, versions or dependencies.
    #[must_use]
    pub fn new(
        key: impl Into<String>,
        kind: RevisionClaimKind,
        identity: SemanticDigest,
        quantity: SemanticDigest,
        route: RevisionRoute,
    ) -> Self {
        Self {
            key: key.into(),
            kind,
            identity,
            derivation: None,
            quantity,
            route,
            versions: Vec::new(),
            rests_on: Vec::new(),
            support: SupportStanding::Supported,
        }
    }
}

/// A lineage and the claims that rest on it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MechanismRevisionScene {
    /// The lineage.
    pub lineage: MechanismLineage,
    /// The claims and decisions.
    pub claims: Vec<RevisionClaim>,
    /// The ledger sources each version rests on beyond its declared evidence identity: the
    /// proposal, fit, selection and validation sources of the revision that made it. A version
    /// is a dependent of every one of them.
    pub evidence: BTreeMap<MechanismVersionId, Vec<SourceId>>,
    /// Identity of the declared structure the claims' identification reads (the graph of the
    /// composition), when the scene states one. Every claim depends on it by a structural
    /// derivation, so a claim identified from the graph alone depends on the graph and not on
    /// nothing.
    pub structure: Option<SemanticDigest>,
}

fn claim_key(key: &str) -> String {
    format!("{CLAIM_PREFIX}{key}")
}

fn version_key(id: MechanismVersionId) -> String {
    format!("{MECHANISM_PREFIX}{}", id.to_hex())
}

fn source_key(id: SourceId) -> String {
    format!("{SOURCE_PREFIX}{}", id.to_hex())
}

fn evidence_source(text: &str) -> Option<SourceId> {
    SourceId::from_hex(text.trim())
}

impl MechanismRevisionScene {
    /// The sources a version rests on: its declared evidence identity when that is a ledger
    /// source, and the sources recorded for the revision that made it.
    fn sources_of(&self, version: MechanismVersionId, evidence_id: &str) -> Vec<SourceId> {
        let mut sources: BTreeSet<SourceId> =
            self.evidence.get(&version).into_iter().flatten().copied().collect();
        sources.extend(evidence_source(evidence_id));
        sources.into_iter().collect()
    }

    /// The claim-level graph of the scene.
    ///
    /// # Errors
    /// A duplicate claim key, a claim naming a version the lineage does not hold or a
    /// claim it rests on that the scene does not declare, or a dependency cycle.
    pub fn graph(&self) -> Result<CompositionGraph, GraphError> {
        let mut graph = CompositionGraph::new();
        let mut sources: BTreeSet<SourceId> = BTreeSet::new();
        for version in self.lineage.versions() {
            let version_sources = self.sources_of(version.id, &version.declaration.evidence_id);
            let node = CompositionNode::new(
                version_key(version.id),
                NodeKind::MechanismRevision,
                version.id.digest(),
            )
            .with_coordinate(coordinate_digest(&version.declaration.output))
            .with_representation(version.operation.as_str())
            .with_evidence(version_sources.clone());
            graph.add_node(node)?;
            sources.extend(version_sources);
        }
        for source in &sources {
            graph.add_node(CompositionNode::new(
                source_key(*source),
                NodeKind::CohortSource,
                source.digest(),
            ))?;
        }
        for version in self.lineage.versions() {
            for source in self.sources_of(version.id, &version.declaration.evidence_id) {
                graph.add_edge(
                    &version_key(version.id),
                    &source_key(source),
                    DependencyKind::Evidence,
                )?;
            }
        }
        if let Some(structure) = self.structure {
            graph.add_node(CompositionNode::new(
                STRUCTURE_KEY.to_owned(),
                NodeKind::MechanismComposition,
                structure,
            ))?;
        }
        for claim in &self.claims {
            let kind = match claim.kind {
                RevisionClaimKind::Result => NodeKind::Claim,
                RevisionClaimKind::Decision => NodeKind::Decision,
            };
            let mut node = CompositionNode::new(claim_key(&claim.key), kind, claim.identity)
                .with_coordinate(claim.quantity);
            node.structure = claim.derivation;
            node.support = claim.support.clone();
            graph.add_node(node)?;
        }
        for claim in &self.claims {
            let key = claim_key(&claim.key);
            if self.structure.is_some() {
                graph.add_edge(&key, STRUCTURE_KEY, DependencyKind::StructuralDerivation)?;
            }
            if claim.route == RevisionRoute::ModelConditional {
                for version in &claim.versions {
                    graph.add_edge(&key, &version_key(*version), DependencyKind::ModelVersion)?;
                    if claim.derivation.is_some() {
                        graph.add_edge(
                            &key,
                            &version_key(*version),
                            DependencyKind::StructuralDerivation,
                        )?;
                    }
                }
            }
            for upstream in &claim.rests_on {
                graph.add_edge(&key, &claim_key(upstream), DependencyKind::Data)?;
            }
        }
        Ok(graph)
    }

    fn claim(&self, key: &str) -> Option<&RevisionClaim> {
        self.claims.iter().find(|c| c.key == key)
    }
}

/// The refusal for a scene whose graph does not build.
#[must_use]
pub fn revision_graph_refusal(error: &GraphError) -> MechanismRevisionRefusal {
    refuse!(
        "graph_invalid",
        REVALIDATION_GRAPH_INVALID,
        error.to_string(),
        "declare each claim once, over versions the lineage holds and claims the scene declares"
    )
}

/// Why a claim is not still valid, in revision terms.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum RevisionReason {
    /// The claim rests on a version that is new in the lineage.
    MechanismAdded {
        /// The version.
        version: MechanismVersionId,
    },
    /// A version the claim rests on was superseded.
    MechanismSuperseded {
        /// The version.
        version: MechanismVersionId,
    },
    /// A version the claim rests on was retired.
    MechanismRetired {
        /// The version.
        version: MechanismVersionId,
    },
    /// The ledger source of a version's evidence was superseded, replaced or updated.
    EvidenceSourceChanged {
        /// The source, as hex.
        source: String,
    },
    /// The ledger source of a version's evidence was withdrawn.
    EvidenceSourceRetired {
        /// The source, as hex.
        source: String,
    },
    /// A version the claim rests on was replaced by a successor whose structure, context,
    /// population, regime or horizon differs, so the claim's identification does not carry.
    MechanismStructureChanged {
        /// The version that was replaced.
        version: MechanismVersionId,
        /// The classes of the revision, joined with commas.
        classes: String,
    },
    /// The claim moved to a revision that needs a new identification derivation, and
    /// no replacement derivation was supplied.
    RequiresReidentification {
        /// The claim.
        claim: String,
        /// The classes of the revision, joined with commas.
        classes: String,
    },
    /// The claim's own derivation, quantity or dependency set changed.
    ClaimChanged {
        /// The claim whose own input changed.
        claim: String,
        /// What changed there.
        cause: NumericalCause,
    },
    /// The claim is new in this scene.
    ClaimAdded {
        /// The claim.
        claim: String,
    },
    /// An observed effect reports a node stale.
    ObservedStale {
        /// The node key.
        node: String,
    },
    /// The claim's own coordinates lie outside the support.
    ClaimUnsupported {
        /// The claim.
        claim: String,
        /// Named coordinates outside the support.
        coordinates: String,
    },
    /// An input the claim cannot do without was retired, replaced or removed.
    InputRetired {
        /// The input key.
        input: String,
    },
}

impl RevisionReason {
    /// Whether the reason withdraws the claim (as opposed to staling its numbers).
    #[must_use]
    pub const fn is_withdrawal(&self) -> bool {
        matches!(
            self,
            Self::MechanismRetired { .. }
                | Self::MechanismStructureChanged { .. }
                | Self::EvidenceSourceRetired { .. }
                | Self::RequiresReidentification { .. }
                | Self::ClaimUnsupported { .. }
                | Self::InputRetired { .. }
        )
    }

    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::MechanismAdded { .. } => "mechanism_added",
            Self::MechanismSuperseded { .. } => "mechanism_superseded",
            Self::MechanismRetired { .. } => "mechanism_retired",
            Self::MechanismStructureChanged { .. } => "mechanism_structure_changed",
            Self::EvidenceSourceChanged { .. } => "evidence_source_changed",
            Self::EvidenceSourceRetired { .. } => "evidence_source_retired",
            Self::RequiresReidentification { .. } => "requires_reidentification",
            Self::ClaimChanged { .. } => "claim_changed",
            Self::ClaimAdded { .. } => "claim_added",
            Self::ObservedStale { .. } => "observed_stale",
            Self::ClaimUnsupported { .. } => "claim_unsupported",
            Self::InputRetired { .. } => "input_retired",
        }
    }
}

/// One claim's classification in revision terms.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RevisionClaimRevalidation {
    /// The claim key.
    pub key: String,
    /// `still_valid`, `recompute` or `withdrawn`.
    pub class: Revalidation,
    /// Why, sorted and distinct. Empty only for a `still_valid` claim.
    pub reasons: Vec<RevisionReason>,
    /// Whether the earlier numbers may still be used.
    pub authority: PriorAuthority,
}

/// Classification of every claim of a scene against an earlier scene.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MechanismRevisionRevalidation {
    claims: BTreeMap<String, RevisionClaimRevalidation>,
    removed: Vec<String>,
    graph: GraphRevalidation,
}

impl MechanismRevisionRevalidation {
    /// The classification of the claim `key`.
    #[must_use]
    pub fn claim(&self, key: &str) -> Option<&RevisionClaimRevalidation> {
        self.claims.get(key)
    }

    /// Every claim in key order.
    pub fn claims(&self) -> impl Iterator<Item = &RevisionClaimRevalidation> {
        self.claims.values()
    }

    /// Every claim as `(key, class, reasons)`, in key order.
    #[must_use]
    pub fn outcomes(&self) -> Vec<(String, Revalidation, Vec<RevisionReason>)> {
        self.claims.values().map(|c| (c.key.clone(), c.class, c.reasons.clone())).collect()
    }

    /// Claim keys of class `class`, sorted.
    #[must_use]
    pub fn keys_of(&self, class: Revalidation) -> Vec<&str> {
        self.claims.values().filter(|c| c.class == class).map(|c| c.key.as_str()).collect()
    }

    /// Claims present in the earlier scene and absent now, sorted.
    #[must_use]
    pub fn removed(&self) -> &[String] {
        &self.removed
    }

    /// The underlying graph classification.
    #[must_use]
    pub const fn graph(&self) -> &GraphRevalidation {
        &self.graph
    }

    /// Identity of the classification.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut w = CanonicalWriter::new("antecedent.mechanism_revision.revalidation");
        w.word(MECHANISM_REVISION_VERSION).bytes(self.graph.identity().as_bytes());
        let claims: Vec<_> = self.claims.values().collect();
        w.ordered_items(&claims, |w, claim| {
            w.text(&claim.key).text(claim.class.as_str());
            w.sorted_set(claim.reasons.clone(), |w, reason| {
                w.text(reason.as_str());
            });
        });
        SemanticDigest::from_bytes(w.finish())
    }
}

/// The effect of the ledger standing of the sources the versions' evidence names, keyed
/// by node key. The standing of a source is the ledger's own: a source is lost when any
/// member of its lineage closure is, so a derived source (a graph discovered from rows, a fit
/// derived from data) follows its parents. A withdrawn member withdraws; a superseded,
/// replaced or updated member has a successor and asks for recomputation. Evidence identities
/// that are not ledger sources, and sources the ledger does not hold, have no effect.
#[must_use]
pub fn source_effects(
    ledger: &EvidenceLedger,
    lineage: &MechanismLineage,
) -> BTreeMap<String, ObservedEffect> {
    let mut out = BTreeMap::new();
    for version in lineage.versions() {
        if let Some(id) = evidence_source(&version.declaration.evidence_id) {
            note_source_loss(ledger, id, &mut out);
        }
    }
    out
}

fn note_source_loss(
    ledger: &EvidenceLedger,
    id: SourceId,
    out: &mut BTreeMap<String, ObservedEffect>,
) {
    if ledger.source(id).is_none() {
        return;
    }
    let Some((member, loss)) = ledger.loss_of(id) else { return };
    let via = if member == id { String::new() } else { format!(":via:{member}") };
    let effect = match loss {
        Loss::Permanent => {
            ObservedEffect::Withdrawn { cause: format!("ledger.source_withdrawn{via}") }
        }
        Loss::Replaceable => {
            let cause = match ledger.source(member).map(|s| &s.status) {
                Some(SourceStatus::Superseded { by, .. }) => {
                    format!("ledger.source_superseded_by:{by}{via}")
                }
                Some(SourceStatus::Replaced { by, .. }) => {
                    format!("ledger.source_replaced_by:{by}{via}")
                }
                Some(SourceStatus::Updated { by, .. }) => {
                    format!("ledger.source_updated_by:{by}{via}")
                }
                _ => format!("ledger.source_replaced{via}"),
            };
            ObservedEffect::Recomputed { cause }
        }
    };
    out.insert(source_key(id), effect);
}

/// [`source_effects`] for every source a scene's versions rest on, including the sources
/// recorded for the revisions that made them.
fn scene_source_effects(
    ledger: &EvidenceLedger,
    scene: &MechanismRevisionScene,
) -> BTreeMap<String, ObservedEffect> {
    let mut out = BTreeMap::new();
    for version in scene.lineage.versions() {
        for id in scene.sources_of(version.id, &version.declaration.evidence_id) {
            note_source_loss(ledger, id, &mut out);
        }
    }
    out
}

fn merge_effect(out: &mut BTreeMap<String, ObservedEffect>, key: String, effect: ObservedEffect) {
    let keep_existing = matches!(out.get(&key), Some(ObservedEffect::Withdrawn { .. }))
        && !matches!(effect, ObservedEffect::Withdrawn { .. });
    if !keep_existing {
        out.insert(key, effect);
    }
}

fn lineage_effects(
    previous: &MechanismRevisionScene,
    current: &MechanismRevisionScene,
) -> BTreeMap<String, ObservedEffect> {
    let mut out = BTreeMap::new();
    for version in current.lineage.versions() {
        match version.status {
            VersionStatus::Retired => merge_effect(
                &mut out,
                version_key(version.id),
                ObservedEffect::Withdrawn { cause: "mechanism_retired".to_owned() },
            ),
            VersionStatus::Superseded { by } => {
                let already = previous
                    .lineage
                    .version(version.id)
                    .is_some_and(|v| matches!(v.status, VersionStatus::Superseded { .. }));
                if !already {
                    // A successor of another structure, context, population, regime or
                    // horizon answers another question: what rested on the old version needs
                    // a new identification, not only new numbers. A successor of the same
                    // coordinates is another realization and is recomputed.
                    let classification = current
                        .lineage
                        .version(by)
                        .map(|next| classify_revision(&version.declaration, &next.declaration));
                    let effect = match classification {
                        Some(c) if c.requires_reidentification() => {
                            let classes =
                                c.classes().iter().map(|k| k.as_str()).collect::<Vec<_>>();
                            ObservedEffect::Withdrawn {
                                cause: format!("{REIDENTIFICATION_CAUSE}:{}", classes.join(",")),
                            }
                        }
                        _ => {
                            ObservedEffect::Recomputed { cause: "mechanism_superseded".to_owned() }
                        }
                    };
                    merge_effect(&mut out, version_key(version.id), effect);
                }
            }
            VersionStatus::Live => {}
        }
    }
    for claim in &current.claims {
        let Some(before) = previous.claim(&claim.key) else { continue };
        if claim.route != RevisionRoute::ModelConditional
            || before.route != RevisionRoute::ModelConditional
            // Losing a derivation cannot satisfy a new identification obligation.
            || (claim.derivation.is_some() && claim.derivation != before.derivation)
        {
            continue;
        }
        let held: BTreeSet<MechanismVersionId> = before.versions.iter().copied().collect();
        let mut classes: BTreeSet<&'static str> = BTreeSet::new();
        for rebound in claim.versions.iter().filter(|v| !held.contains(v)) {
            let Some(next) = current.lineage.version(*rebound) else { continue };
            for old in &held {
                let Some(old_version) = current.lineage.version(*old) else { continue };
                let replaced_by_it = matches!(
                    old_version.status,
                    VersionStatus::Superseded { by } if by == *rebound
                );
                if !(next.parents.contains(old) || replaced_by_it) {
                    continue;
                }
                let classification = classify_revision(&old_version.declaration, &next.declaration);
                if classification.requires_reidentification() {
                    classes.extend(classification.classes().iter().map(|c| c.as_str()));
                }
            }
        }
        if !classes.is_empty() {
            let joined = classes.into_iter().collect::<Vec<_>>().join(",");
            merge_effect(
                &mut out,
                claim_key(&claim.key),
                ObservedEffect::Withdrawn { cause: format!("{REIDENTIFICATION_CAUSE}:{joined}") },
            );
        }
    }
    out
}

fn version_of(origin: &str) -> Option<MechanismVersionId> {
    origin.strip_prefix(MECHANISM_PREFIX).and_then(MechanismVersionId::from_hex)
}

fn numerical_reason(origin: &str, cause: NumericalCause) -> RevisionReason {
    if let Some(version) = version_of(origin) {
        return match cause {
            NumericalCause::Observed => RevisionReason::MechanismSuperseded { version },
            NumericalCause::Added => RevisionReason::MechanismAdded { version },
            cause => RevisionReason::ClaimChanged { claim: origin.to_owned(), cause },
        };
    }
    if let Some(source) = origin.strip_prefix(SOURCE_PREFIX) {
        return RevisionReason::EvidenceSourceChanged { source: source.to_owned() };
    }
    let claim = origin.strip_prefix(CLAIM_PREFIX).unwrap_or(origin).to_owned();
    match cause {
        NumericalCause::Added => RevisionReason::ClaimAdded { claim },
        NumericalCause::Observed => RevisionReason::ObservedStale { node: claim },
        cause => RevisionReason::ClaimChanged { claim, cause },
    }
}

fn withdrawal_reason(kind: WithdrawalKind, origin: &str, detail: &str) -> RevisionReason {
    let name = origin
        .strip_prefix(CLAIM_PREFIX)
        .or_else(|| origin.strip_prefix(SOURCE_PREFIX))
        .unwrap_or(origin)
        .to_owned();
    match kind {
        WithdrawalKind::Support => {
            RevisionReason::ClaimUnsupported { claim: name, coordinates: detail.to_owned() }
        }
        WithdrawalKind::Retired => {
            if let Some(version) = version_of(origin) {
                if let Some(classes) = detail
                    .strip_prefix(REIDENTIFICATION_CAUSE)
                    .map(|rest| rest.trim_start_matches(':'))
                {
                    return RevisionReason::MechanismStructureChanged {
                        version,
                        classes: classes.to_owned(),
                    };
                }
                RevisionReason::MechanismRetired { version }
            } else if origin.starts_with(SOURCE_PREFIX) {
                RevisionReason::EvidenceSourceRetired { source: name }
            } else if let Some(classes) =
                detail.strip_prefix(REIDENTIFICATION_CAUSE).map(|rest| rest.trim_start_matches(':'))
            {
                RevisionReason::RequiresReidentification {
                    claim: name,
                    classes: classes.to_owned(),
                }
            } else {
                RevisionReason::InputRetired { input: name }
            }
        }
        _ => RevisionReason::InputRetired { input: name },
    }
}

/// Classify every claim and decision of `current` against `previous`.
///
/// The effects come from three places: the lineage (a version retired in `current` is
/// withdrawn, one newly superseded asks for recomputation), the ledger standing of the
/// sources of the versions' evidence ([`source_effects`]), and `effects`, which carries
/// anything else a recalculation plan or claim freshness says about a node, keyed by
/// the node keys of [`MechanismRevisionScene::graph`] (`claim:<key>`,
/// `mechanism:<hex>`, `source:<hex>`). A withdrawal from any place wins.
///
/// A claim that moved to a version whose revision changed the target, a context, the
/// population, the horizon or the structure, and lacks a new identification
/// derivation, is withdrawn with [`RevisionReason::RequiresReidentification`]; a claim that
/// carries a new derivation is recomputed.
///
/// # Errors
/// A scene whose graph does not build or validate.
pub fn revalidate_mechanism_revision(
    previous: &MechanismRevisionScene,
    current: &MechanismRevisionScene,
    ledger: &EvidenceLedger,
    effects: &BTreeMap<String, ObservedEffect>,
) -> Result<MechanismRevisionRevalidation, GraphError> {
    let before = previous.graph()?;
    let after = current.graph()?;
    let mut all = effects.clone();
    for (key, effect) in lineage_effects(previous, current) {
        merge_effect(&mut all, key, effect);
    }
    for (key, effect) in scene_source_effects(ledger, current) {
        merge_effect(&mut all, key, effect);
    }
    let graph = revalidate(&before, &after, &all)?;
    let mut claims = BTreeMap::new();
    for claim in &current.claims {
        let node_key = claim_key(&claim.key);
        let inner = graph
            .claim(&node_key)
            .cloned()
            .ok_or_else(|| GraphError::UnknownNode(node_key.clone()))?;
        let mut reasons: BTreeSet<RevisionReason> = BTreeSet::new();
        for numerical in &inner.numerical {
            reasons.insert(numerical_reason(&numerical.origin, numerical.cause));
        }
        for withdrawal in &inner.withdrawals {
            reasons.insert(withdrawal_reason(
                withdrawal.kind,
                &withdrawal.origin,
                &withdrawal.detail,
            ));
        }
        claims.insert(
            claim.key.clone(),
            RevisionClaimRevalidation {
                key: claim.key.clone(),
                class: inner.class,
                reasons: reasons.into_iter().collect(),
                authority: inner.authority,
            },
        );
    }
    let current_keys: BTreeSet<&str> = current.claims.iter().map(|c| c.key.as_str()).collect();
    let removed = previous
        .claims
        .iter()
        .filter(|c| !current_keys.contains(c.key.as_str()))
        .map(|c| c.key.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    Ok(MechanismRevisionRevalidation { claims, removed, graph })
}

#[cfg(test)]
mod identity_collection_review {
    use super::*;
    use crate::identity_laws::assert_injective;

    #[test]
    fn site_revalidation_claim_keys_classes_and_reason_tags() {
        let graph =
            revalidate(&CompositionGraph::new(), &CompositionGraph::new(), &BTreeMap::new())
                .unwrap();
        let mut cases = Vec::new();
        for classes in 0..4 {
            for reasons in 0..4 {
                for reverse in [false, true] {
                    let mut entries = Vec::new();
                    for i in 0..2 {
                        let key = if i == 0 { "a" } else { "b" };
                        let reason = if reasons & (1 << i) == 0 {
                            RevisionReason::ClaimAdded { claim: key.into() }
                        } else {
                            RevisionReason::ObservedStale { node: key.into() }
                        };
                        entries.push((
                            key.to_owned(),
                            RevisionClaimRevalidation {
                                key: key.into(),
                                class: if classes & (1 << i) == 0 {
                                    Revalidation::Recompute
                                } else {
                                    Revalidation::Withdrawn
                                },
                                reasons: vec![reason],
                                authority: PriorAuthority::NotRetained,
                            },
                        ));
                    }
                    if reverse {
                        entries.reverse();
                    }
                    let value = MechanismRevisionRevalidation {
                        claims: entries.into_iter().collect(),
                        removed: vec![],
                        graph: graph.clone(),
                    };
                    cases.push(((classes, reasons), value));
                }
            }
        }
        assert_injective(&cases, |(key, _)| *key, |(_, value)| Some(value.identity()));
    }
    #[test]
    fn site_revalidation_binds_same_tag_payload_through_graph() {
        let scene = MechanismRevisionScene {
            lineage: MechanismLineage::new(),
            claims: vec![RevisionClaim::new(
                "x",
                RevisionClaimKind::Result,
                SemanticDigest::from_bytes([1; 32]),
                SemanticDigest::from_bytes([2; 32]),
                RevisionRoute::ModelConditional,
            )],
            evidence: BTreeMap::new(),
            structure: None,
        };
        let run = |classes: &str| {
            let effects = BTreeMap::from([(
                "claim:x".into(),
                ObservedEffect::Withdrawn { cause: format!("requires_reidentification:{classes}") },
            )]);
            revalidate_mechanism_revision(&scene, &scene, &EvidenceLedger::new(), &effects).unwrap()
        };
        let a = run("alpha");
        let b = run("beta");
        let ra = &a.claim("x").unwrap().reasons;
        let rb = &b.claim("x").unwrap().reasons;
        assert_eq!(ra.len(), 1);
        assert_eq!(rb.len(), 1);
        assert_eq!(ra[0].as_str(), rb[0].as_str());
        assert_ne!(ra, rb);
        assert_ne!(a.graph().identity(), b.graph().identity());
        assert_ne!(a.identity(), b.identity());
    }
}
