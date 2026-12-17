//! Transformation-effect reports for incremental compilation.
//!
//! Labels are a set, not a total order: an operation can preserve
//! identification, invalidate support, and require estimation at once.
//! Composition unions layer effects and keeps obligations keyed by id and
//! scope; it cannot drop an earlier unresolved obligation.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::evidence_obligation::scope_label;
use crate::obligation::{
    ObligationComponent, ObligationRecord, ObligationScope, obligation_scope_disagreement,
};
use antecedent_core::identity::{IdentityRef, SemanticDigest};

/// One semantic layer a transformation can affect.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
#[non_exhaustive]
pub enum SemanticLayer {
    /// Causal target / query identity.
    Target,
    /// Structural identification.
    Identification,
    /// Supported program (premises + products + inferential commitments).
    Program,
    /// Inference binding (priors, numeric knobs, validation).
    Inference,
    /// Empirical support.
    Support,
    /// Bound data / snapshot.
    Data,
    /// Physical execution resources.
    Execution,
    /// Published results.
    Results,
}

impl SemanticLayer {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Target => "target",
            Self::Identification => "identification",
            Self::Program => "program",
            Self::Inference => "inference",
            Self::Support => "support",
            Self::Data => "data",
            Self::Execution => "execution",
            Self::Results => "results",
        }
    }
}

/// Effect of a transformation on one layer.
///
/// Not a total order — several variants may apply to the same layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
#[non_exhaustive]
pub enum TransformEffect {
    /// Layer meaning is unchanged.
    Preserves,
    /// Layer meaning is weaker (e.g. a lossy view).
    Weakens,
    /// Identification products must be recomputed.
    RequiresReidentification,
    /// Estimation / scores / posterior must be recomputed.
    RequiresReestimation,
    /// Layer products are no longer valid.
    Invalidates,
    /// The transformation is refused for this layer.
    Refused,
}

impl TransformEffect {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Preserves => "preserves",
            Self::Weakens => "weakens",
            Self::RequiresReidentification => "requires_reidentification",
            Self::RequiresReestimation => "requires_reestimation",
            Self::Invalidates => "invalidates",
            Self::Refused => "refused",
        }
    }
}

/// Effects recorded for one semantic layer.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct LayerEffect {
    /// Layer these effects apply to.
    pub layer: SemanticLayer,
    /// Distinct effects; order is canonical (sorted).
    pub effects: Arc<[TransformEffect]>,
}

impl LayerEffect {
    /// Construct from an iterator of effects (deduplicated and sorted).
    #[must_use]
    pub fn new(layer: SemanticLayer, effects: impl IntoIterator<Item = TransformEffect>) -> Self {
        let effects = antecedent_core::canonical_order::set(effects.into_iter().collect());
        Self { layer, effects: Arc::from(effects) }
    }

    /// Union with another report on the same layer.
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        debug_assert_eq!(self.layer, other.layer);
        Self::new(self.layer, self.effects.iter().copied().chain(other.effects.iter().copied()))
    }

    /// Whether this layer was refused.
    #[must_use]
    fn is_refused(&self) -> bool {
        self.effects.contains(&TransformEffect::Refused)
    }
}

/// Caller intent for a transformation preview.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum TransformIntent {
    /// Display precision or a view that retains the full contract reference.
    DisplayPrecision,
    /// Compatible data append/replace (same observation contract).
    CompatibleDataReplace,
    /// Supported prepared `retarget`.
    Retarget,
    /// Display-only filter; not a new population or query.
    FilterDisplay,
    /// Declared population reweighting.
    FilterPopulation,
    /// New conditional causal query.
    NewConditionalQuery,
    /// Change graph, query, intervention policy, horizon, or structural assumption.
    ChangeGraph,
    /// Change prior or its mapping.
    ChangePrior,
    /// Change only physical execution policy.
    ChangePhysicalPolicy,
    /// Average an unweighted CPDAG/PAG class into a probability-weighted mixture.
    AverageUnweightedClass,
    /// Refit a mechanism on new or replaced evidence under the same coordinate.
    RefitMechanism,
    /// Specialize a mechanism to another context (population, regime or horizon).
    SpecializeMechanism,
    /// Revise the structure of a mechanism (parents, conditioning, shared causes).
    ReviseMechanismStructure,
    /// Supersede a mechanism version by another version.
    SupersedeMechanism,
    /// Retire a mechanism version.
    RetireMechanism,
}

impl TransformIntent {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DisplayPrecision => "display_precision",
            Self::CompatibleDataReplace => "compatible_data_replace",
            Self::Retarget => "retarget",
            Self::FilterDisplay => "filter_display",
            Self::FilterPopulation => "filter_population",
            Self::NewConditionalQuery => "new_conditional_query",
            Self::ChangeGraph => "change_graph",
            Self::ChangePrior => "change_prior",
            Self::ChangePhysicalPolicy => "change_physical_policy",
            Self::AverageUnweightedClass => "average_unweighted_class",
            Self::RefitMechanism => "refit_mechanism",
            Self::SpecializeMechanism => "specialize_mechanism",
            Self::ReviseMechanismStructure => "revise_mechanism_structure",
            Self::SupersedeMechanism => "supersede_mechanism",
            Self::RetireMechanism => "retire_mechanism",
        }
    }
}

/// Inspectable effect of one transformation, including input identities.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct TransformationReport {
    /// Intent that produced this report.
    pub intent: TransformIntent,
    /// Input identities the preview is bound to.
    pub input_identities: Arc<[IdentityRef]>,
    /// Per-layer effects.
    pub layer_effects: Arc<[LayerEffect]>,
    /// Obligations introduced or retained.
    pub obligations: Arc<[ObligationRecord]>,
    /// Whether any layer refused the transformation.
    pub refused: bool,
    /// Reason-coded refusal the apply of this transformation raises on the
    /// previewed handle, when the handle cannot perform it at all.
    pub refusal: Option<Arc<str>>,
}

impl TransformationReport {
    /// Construct a report with canonical layer order.
    #[must_use]
    pub fn new(
        intent: TransformIntent,
        input_identities: impl Into<Arc<[IdentityRef]>>,
        layer_effects: impl IntoIterator<Item = LayerEffect>,
        obligations: impl Into<Arc<[ObligationRecord]>>,
    ) -> Self {
        // Ordered by the whole layer entry, so two entries of one layer never keep caller order.
        let layer_effects =
            antecedent_core::canonical_order::multiset(layer_effects.into_iter().collect());
        let refused = layer_effects.iter().any(LayerEffect::is_refused);
        Self {
            intent,
            input_identities: input_identities.into(),
            layer_effects: Arc::from(layer_effects),
            obligations: obligations.into(),
            refused,
            refusal: None,
        }
    }

    /// Mark the transformation refused on the previewed handle.
    ///
    /// `refusal` is the reason-coded message the apply raises; the program and
    /// results layers record the refusal, so [`Self::refused`] agrees with it.
    #[must_use]
    pub fn refused_on_handle(mut self, refusal: impl Into<Arc<str>>) -> Self {
        let mut layers: Vec<LayerEffect> = self.layer_effects.iter().cloned().collect();
        for layer in [SemanticLayer::Program, SemanticLayer::Results] {
            let refused = LayerEffect::new(layer, [TransformEffect::Refused]);
            match layers.iter_mut().find(|entry| entry.layer == layer) {
                Some(entry) => *entry = entry.union(&refused),
                None => layers.push(refused),
            }
        }
        self.layer_effects = Arc::from(antecedent_core::canonical_order::multiset(layers));
        self.refused = true;
        self.refusal = Some(refusal.into());
        self
    }

    /// Effects recorded for `layer`, if any.
    #[must_use]
    pub fn layer(&self, layer: SemanticLayer) -> Option<&LayerEffect> {
        self.layer_effects.iter().find(|entry| entry.layer == layer)
    }

    /// Whether this preview still matches the supplied program identity.
    #[must_use]
    pub fn binds_program(&self, program: SemanticDigest) -> bool {
        self.input_identities.iter().any(|id| {
            id.domain == antecedent_core::identity::IdentityDomain::Program && id.digest == program
        })
    }

    /// Whether all frozen contract inputs still match, including the data snapshot.
    ///
    /// Program equality alone cannot detect a refresh that preserves the target
    /// and identification. This is a freshness check, not an execution support.
    #[must_use]
    pub fn binds_contract(
        &self,
        identities: &antecedent_core::identity::ContractIdentities,
    ) -> bool {
        self.input_identities == identities.refs()
    }

    /// Compose `self` then `next`. Layer effects are unioned and obligations are
    /// kept under the rules below; a later `Preserves` cannot erase an earlier
    /// `Invalidates` or unresolved obligation.
    ///
    /// Obligations are keyed by id and scope. An identical record is kept once.
    /// Of several unresolved records with one key that differ only in their
    /// description, the earliest is kept; unresolved records that differ in
    /// kind, status, check, evidence, source or assumption are all kept. A
    /// resolved record is never deleted, and an unresolved record never hides
    /// one: both are kept. A resolved record that carries evidence and shares
    /// the key of an unresolved record discharges it: the resolved record is
    /// appended and the unresolved record stays as lineage, so the discharge is
    /// the same-key resolved record carrying evidence. A resolved record
    /// without evidence discharges nothing. Records with the same id and
    /// different scopes cannot be merged: both are kept and the composed report
    /// is refused, naming the id and the scopes. The result lists records by
    /// key, then status, with a stable order within equal keys.
    ///
    /// The composed report binds `self`'s input identities: the chain starts
    /// from that state, so it cannot authorize execution after those
    /// identities change.
    #[must_use]
    pub fn compose(&self, next: &Self) -> Self {
        let mut layers: Vec<LayerEffect> = self.layer_effects.iter().cloned().collect();
        for incoming in next.layer_effects.iter() {
            if let Some(existing) = layers.iter_mut().find(|layer| layer.layer == incoming.layer) {
                *existing = existing.union(incoming);
            } else {
                layers.push(incoming.clone());
            }
        }
        let mut book = ObligationBook::default();
        for obligation in self.obligations.iter().chain(next.obligations.iter()) {
            book.insert(obligation);
        }
        let conflict = book.conflict_message();
        let mut composed =
            Self::new(next.intent, self.input_identities.clone(), layers, book.into_records());
        // A refusal anywhere in the chain refuses the chain.
        let refusal = self.refusal.clone().or_else(|| next.refusal.clone());
        if let Some(message) = conflict {
            composed.refused_on_handle(refusal.unwrap_or_else(|| Arc::from(message)))
        } else {
            composed.refusal = refusal;
            composed
        }
    }
}

/// Obligation records of a composition, grouped by key (id, scope).
///
/// Each group holds at most one unresolved record and every distinct resolved
/// record; `scopes_by_id` records every scope an id was seen with.
#[derive(Default)]
struct ObligationBook {
    groups: BTreeMap<(Arc<str>, ObligationScope), Vec<ObligationRecord>>,
    scopes_by_id: BTreeMap<Arc<str>, BTreeSet<ObligationScope>>,
}

impl ObligationBook {
    /// Apply the composition decision to one incoming record.
    fn insert(&mut self, incoming: &ObligationRecord) {
        let key = (incoming.id.clone(), incoming.scope);
        let group = self.groups.get(&key);
        let same_key = group.is_some();
        let identical = group.is_some_and(|records| records.contains(incoming));
        let key_has_unresolved =
            group.is_some_and(|records| records.iter().any(ObligationRecord::is_unresolved));
        let text_only_duplicate = incoming.is_unresolved()
            && group.is_some_and(|records| {
                records.iter().any(|record| {
                    record.is_unresolved() && differs_only_in_description(record, incoming)
                })
            });
        let same_id = self.scopes_by_id.contains_key(&incoming.id);
        let evidence_present = incoming.evidence.as_deref().is_some_and(|text| !text.is_empty());
        match obligation_decision(
            identical,
            text_only_duplicate,
            same_id,
            same_key,
            !incoming.is_unresolved(),
            key_has_unresolved,
            evidence_present,
        ) {
            ObligationDecision::Skip => {}
            ObligationDecision::Append
            | ObligationDecision::AppendAsDischarge
            | ObligationDecision::Conflict => {
                self.scopes_by_id.entry(incoming.id.clone()).or_default().insert(incoming.scope);
                self.groups.entry(key).or_default().push(incoming.clone());
            }
        }
    }

    /// Every id held under more than one scope, in id order.
    fn conflicting_ids(&self) -> Vec<Arc<str>> {
        self.scopes_by_id
            .iter()
            .filter(|(_, scopes)| scopes.len() > 1)
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// The refusal message naming every id held under more than one scope.
    fn conflict_message(&self) -> Option<String> {
        let parts: Vec<String> = self
            .scopes_by_id
            .iter()
            .filter(|(_, scopes)| scopes.len() > 1)
            .map(|(id, scopes)| {
                let labels: Vec<String> = scopes.iter().map(|scope| scope_label(*scope)).collect();
                format!("obligation {id} is bound to different scopes ({})", labels.join(", "))
            })
            .collect();
        if parts.is_empty() {
            None
        } else {
            Some(format!("obligation_scope_conflict: {}", parts.join("; ")))
        }
    }

    /// Records in canonical order: by key, then status, then a stable order.
    fn into_records(self) -> Vec<ObligationRecord> {
        let mut out = Vec::new();
        for records in self.groups.into_values() {
            // Ordered by every field, so records that differ in any field never keep
            // insertion order; identical records were skipped on insertion.
            let order: Vec<usize> = antecedent_core::canonical_order::multiset(
                records
                    .iter()
                    .enumerate()
                    .map(|(position, record)| (record_order(record), position))
                    .collect(),
            )
            .into_iter()
            .map(|(_, position)| position)
            .collect();
            out.extend(order.into_iter().map(|position| records[position].clone()));
        }
        out
    }
}

/// Whether two records agree on every field except the description.
fn differs_only_in_description(a: &ObligationRecord, b: &ObligationRecord) -> bool {
    a.id == b.id
        && a.scope == b.scope
        && a.source == b.source
        && a.kind == b.kind
        && a.status == b.status
        && a.required_check == b.required_check
        && a.evidence == b.evidence
        && a.assumption == b.assumption
}

/// What orders records that share a key: status, kind, evidence, required check, description,
/// then how the assumption entered and the assumption itself.
type RecordOrder<'a> = (
    &'static str,
    &'static str,
    Option<&'a str>,
    Option<&'a str>,
    &'a str,
    (u8, &'a str),
    Option<[u8; 32]>,
);

fn record_order(record: &ObligationRecord) -> RecordOrder<'_> {
    use antecedent_core::CanonicalEncode;
    use antecedent_core::assumption::AssumptionSource;
    let source = match &record.source {
        AssumptionSource::UserDeclared => (1, ""),
        AssumptionSource::AlgorithmDefault { algorithm } => (2, &**algorithm),
        AssumptionSource::Artifact => (3, ""),
        AssumptionSource::Derived { from } => (4, &**from),
    };
    let assumption = record.assumption.as_ref().map(|assumption| {
        let mut writer = antecedent_core::CanonicalWriter::new("antecedent.transform.record_order");
        assumption.encode(&mut writer);
        writer.finish()
    });
    (
        record.status.as_str(),
        record.kind.as_str(),
        record.evidence.as_deref(),
        record.required_check.as_deref(),
        &*record.description,
        source,
        assumption,
    )
}

/// An id held under more than one binding when obligation sets are composed.
#[doc(hidden)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObligationBindingConflict {
    /// Every conflicting id, in id order.
    pub ids: Vec<Arc<str>>,
}

/// Compose obligation records under the rules of [`TransformationReport::compose`],
/// given in the order the composition visits them.
///
/// The records are the obligations of every input, in input order; the result is
/// the kept set in canonical order (by id and binding, then status). Order
/// matters only for which of several unresolved records that differ only in
/// their description is kept: the earliest.
///
/// # Errors
/// [`ObligationBindingConflict`] when an id is held under two different bindings.
#[doc(hidden)]
pub fn compose_obligation_records<'a>(
    records: impl IntoIterator<Item = &'a ObligationRecord>,
) -> Result<Vec<ObligationRecord>, ObligationBindingConflict> {
    let mut book = ObligationBook::default();
    for record in records {
        book.insert(record);
    }
    let ids = book.conflicting_ids();
    if ids.is_empty() { Ok(book.into_records()) } else { Err(ObligationBindingConflict { ids }) }
}

/// For every id that [`compose_obligation_records`] would refuse, the components in which the
/// scopes it is held under disagree (population, units, horizon, quantity and the rest of
/// [`ObligationComponent`]), in id order and in component order. Empty when nothing conflicts.
#[doc(hidden)]
#[must_use]
pub fn obligation_binding_disagreements<'a>(
    records: impl IntoIterator<Item = &'a ObligationRecord>,
) -> Vec<(Arc<str>, Vec<ObligationComponent>)> {
    let mut book = ObligationBook::default();
    for record in records {
        book.insert(record);
    }
    book.scopes_by_id
        .iter()
        .filter(|(_, scopes)| scopes.len() > 1)
        .map(|(id, scopes)| {
            let scopes: Vec<ObligationScope> = scopes.iter().copied().collect();
            let mut parts = BTreeSet::new();
            for (i, a) in scopes.iter().enumerate() {
                for b in &scopes[i + 1..] {
                    parts.extend(obligation_scope_disagreement(*a, *b));
                }
            }
            (id.clone(), parts.into_iter().collect())
        })
        .collect()
}

/// What composition does with one incoming obligation record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ObligationDecision {
    /// Already recorded, or an unresolved record that repeats a recorded one
    /// except for its description.
    Skip,
    /// Append it; every record already present stays.
    Append,
    /// Append a resolved record that discharges the unresolved record with its
    /// key; that record stays as lineage.
    AppendAsDischarge,
    /// The id is already present under another scope: keep both and refuse.
    Conflict,
}

/// Whether an incoming record cannot merge with the records already present:
/// its id is present, but not under its scope.
const fn obligation_conflict(same_id: bool, same_key: bool) -> bool {
    same_id && !same_key
}

/// Whether an incoming resolved record discharges an existing unresolved one:
/// the existing record is unresolved, the incoming record is resolved and
/// carries evidence, and both have the same key.
#[allow(clippy::fn_params_excessive_bools, reason = "each flag is one fact about the two records")]
const fn discharge_valid(
    existing_unresolved: bool,
    incoming_resolved: bool,
    evidence_present: bool,
    same_key: bool,
) -> bool {
    existing_unresolved && incoming_resolved && evidence_present && same_key
}

/// The composition rule for one incoming obligation record, given whether an
/// identical record is present, whether an unresolved record that differs only
/// in description is present (always false for a resolved incoming record),
/// whether any record with its id is present, whether any with its key is
/// present, whether it is resolved, whether the records with its key include an
/// unresolved one, and whether it carries evidence.
#[allow(
    clippy::fn_params_excessive_bools,
    reason = "each flag is one fact about the incoming record"
)]
const fn obligation_decision(
    identical: bool,
    text_only_duplicate: bool,
    same_id: bool,
    same_key: bool,
    incoming_resolved: bool,
    key_has_unresolved: bool,
    evidence_present: bool,
) -> ObligationDecision {
    if obligation_conflict(same_id, same_key) {
        ObligationDecision::Conflict
    } else if identical || text_only_duplicate {
        ObligationDecision::Skip
    } else if discharge_valid(key_has_unresolved, incoming_resolved, evidence_present, same_key) {
        ObligationDecision::AppendAsDischarge
    } else {
        ObligationDecision::Append
    }
}

/// Standard per-intent layer effects used by preview and apply.
#[must_use]
pub fn intent_effects(intent: TransformIntent) -> Arc<[LayerEffect]> {
    use SemanticLayer::{
        Data, Execution, Identification, Inference, Program, Results, Support, Target,
    };
    use TransformEffect::{
        Invalidates, Preserves, RequiresReestimation, RequiresReidentification, Weakens,
    };
    let layers = match intent {
        TransformIntent::DisplayPrecision | TransformIntent::FilterDisplay => vec![
            LayerEffect::new(Target, [Preserves]),
            LayerEffect::new(Identification, [Preserves]),
            LayerEffect::new(Program, [Preserves]),
            LayerEffect::new(Results, [Weakens]),
        ],
        TransformIntent::CompatibleDataReplace => vec![
            LayerEffect::new(Target, [Preserves]),
            LayerEffect::new(Identification, [Preserves]),
            LayerEffect::new(Program, [Preserves]),
            LayerEffect::new(Support, [Invalidates, RequiresReestimation]),
            LayerEffect::new(Data, [Invalidates]),
            LayerEffect::new(Inference, [Invalidates, RequiresReestimation]),
            LayerEffect::new(Results, [Invalidates]),
        ],
        TransformIntent::Retarget => vec![
            LayerEffect::new(Target, [Invalidates]),
            LayerEffect::new(Identification, [Preserves]),
            LayerEffect::new(Program, [Invalidates]),
            LayerEffect::new(Support, [RequiresReestimation]),
            LayerEffect::new(Data, [Preserves]),
            LayerEffect::new(Inference, [Preserves]),
            LayerEffect::new(Execution, [Invalidates]),
            LayerEffect::new(Results, [Invalidates]),
        ],
        TransformIntent::FilterPopulation | TransformIntent::NewConditionalQuery => vec![
            LayerEffect::new(Target, [Invalidates]),
            LayerEffect::new(Identification, [RequiresReidentification]),
            LayerEffect::new(Program, [Invalidates]),
            LayerEffect::new(Results, [Invalidates]),
        ],
        TransformIntent::ChangeGraph => vec![
            LayerEffect::new(Target, [Preserves]),
            LayerEffect::new(Identification, [RequiresReidentification, Invalidates]),
            LayerEffect::new(Program, [Invalidates]),
            LayerEffect::new(Results, [Invalidates]),
        ],
        TransformIntent::ChangePrior | TransformIntent::RefitMechanism => vec![
            LayerEffect::new(Target, [Preserves]),
            LayerEffect::new(Identification, [Preserves]),
            LayerEffect::new(Program, [Preserves]),
            LayerEffect::new(Inference, [Invalidates, RequiresReestimation]),
            LayerEffect::new(Results, [Invalidates]),
        ],
        TransformIntent::ChangePhysicalPolicy => vec![
            LayerEffect::new(Target, [Preserves]),
            LayerEffect::new(Identification, [Preserves]),
            LayerEffect::new(Program, [Preserves]),
            LayerEffect::new(Execution, [Invalidates]),
        ],
        TransformIntent::AverageUnweightedClass => vec![
            LayerEffect::new(Target, [Preserves]),
            LayerEffect::new(Identification, [TransformEffect::Refused, Preserves]),
            LayerEffect::new(Program, [TransformEffect::Refused]),
            LayerEffect::new(Results, [TransformEffect::Refused]),
        ],
        TransformIntent::SpecializeMechanism => vec![
            LayerEffect::new(Target, [Preserves]),
            LayerEffect::new(Identification, [RequiresReidentification]),
            LayerEffect::new(Program, [Invalidates]),
            LayerEffect::new(Inference, [Invalidates, RequiresReestimation]),
            LayerEffect::new(Results, [Invalidates]),
        ],
        TransformIntent::ReviseMechanismStructure | TransformIntent::SupersedeMechanism => vec![
            LayerEffect::new(Target, [Preserves]),
            LayerEffect::new(Identification, [RequiresReidentification, Invalidates]),
            LayerEffect::new(Program, [Invalidates]),
            LayerEffect::new(Inference, [Invalidates, RequiresReestimation]),
            LayerEffect::new(Results, [Invalidates]),
        ],
        TransformIntent::RetireMechanism => vec![
            LayerEffect::new(Target, [Preserves]),
            LayerEffect::new(Identification, [Invalidates]),
            LayerEffect::new(Program, [Invalidates]),
            LayerEffect::new(Inference, [Invalidates]),
            LayerEffect::new(Results, [Invalidates]),
        ],
    };
    Arc::from(layers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::obligation::{ObligationKind, ObligationRecord, ObligationScope};
    use antecedent_core::assumption::{AssumptionSource, AssumptionStatus};
    use antecedent_core::identity::{IdentityDomain, SemanticDigest};

    fn digest(byte: u8) -> SemanticDigest {
        let mut bytes = [0u8; 32];
        bytes[0] = byte;
        SemanticDigest::from_bytes(bytes)
    }

    fn obligation(id: &str) -> ObligationRecord {
        ObligationRecord::new(
            id,
            ObligationScope::Program,
            AssumptionSource::UserDeclared,
            ObligationKind::CheckNotRun,
            AssumptionStatus::Declared,
            "pending check",
        )
    }

    #[test]
    fn composition_cannot_drop_unresolved_obligations() {
        let program = digest(1);
        let input = [IdentityRef::new(IdentityDomain::Program, program)];
        let first = TransformationReport::new(
            TransformIntent::CompatibleDataReplace,
            input,
            intent_effects(TransformIntent::CompatibleDataReplace).iter().cloned(),
            [obligation("overlap")],
        );
        let second = TransformationReport::new(
            TransformIntent::DisplayPrecision,
            input,
            intent_effects(TransformIntent::DisplayPrecision).iter().cloned(),
            [],
        );
        let chained = first.compose(&second);
        assert!(chained.obligations.iter().any(|o| &*o.id == "overlap"));
        assert!(chained.obligations.iter().any(ObligationRecord::is_unresolved));
        let support = chained.layer(SemanticLayer::Support).expect("support layer");
        assert!(support.effects.contains(&TransformEffect::Invalidates));
        assert!(support.effects.contains(&TransformEffect::RequiresReestimation));
        let identification = chained.layer(SemanticLayer::Identification).expect("id layer");
        assert!(identification.effects.contains(&TransformEffect::Preserves));
    }

    #[test]
    fn later_failed_check_reusing_an_id_survives_composition() {
        let first_input = [IdentityRef::new(IdentityDomain::Program, digest(1))];
        let second_input = [IdentityRef::new(IdentityDomain::Program, digest(2))];
        let supported = ObligationRecord::new(
            "overlap",
            ObligationScope::Program,
            AssumptionSource::UserDeclared,
            ObligationKind::EmpiricalDiagnostic,
            AssumptionStatus::Supported,
            "overlap diagnostic passed",
        );
        let failed = ObligationRecord::new(
            "overlap",
            ObligationScope::Program,
            AssumptionSource::UserDeclared,
            ObligationKind::FailedCheck,
            AssumptionStatus::Contradicted,
            "overlap diagnostic failed on the new data",
        );
        assert!(!supported.is_unresolved());
        assert!(failed.is_unresolved());
        let first = TransformationReport::new(
            TransformIntent::CompatibleDataReplace,
            first_input,
            intent_effects(TransformIntent::CompatibleDataReplace).iter().cloned(),
            [supported.clone()],
        );
        let second = TransformationReport::new(
            TransformIntent::CompatibleDataReplace,
            second_input,
            intent_effects(TransformIntent::CompatibleDataReplace).iter().cloned(),
            [failed.clone()],
        );
        let chained = first.compose(&second);
        assert!(chained.obligations.contains(&failed));
        assert!(chained.obligations.iter().any(ObligationRecord::is_unresolved));
        assert_eq!(chained.input_identities.as_ref(), first_input.as_slice());

        // A later resolved record cannot erase an earlier unresolved one.
        let reversed = second.compose(&first);
        assert!(reversed.obligations.contains(&failed));
        assert_eq!(reversed.input_identities.as_ref(), second_input.as_slice());
    }

    fn record(
        id: &str,
        scope: ObligationScope,
        kind: ObligationKind,
        status: AssumptionStatus,
        description: &str,
    ) -> ObligationRecord {
        ObligationRecord::new(id, scope, AssumptionSource::UserDeclared, kind, status, description)
    }

    /// An unresolved obligation on the program scope.
    fn open(id: &str, description: &str) -> ObligationRecord {
        record(
            id,
            ObligationScope::Program,
            ObligationKind::CheckNotRun,
            AssumptionStatus::Declared,
            description,
        )
    }

    /// A resolved obligation on the program scope, with optional evidence.
    fn settled(id: &str, description: &str, evidence: Option<&str>) -> ObligationRecord {
        let mut settled = record(
            id,
            ObligationScope::Program,
            ObligationKind::EmpiricalDiagnostic,
            AssumptionStatus::Supported,
            description,
        );
        settled.evidence = evidence.map(Arc::<str>::from);
        settled
    }

    fn report_of(obligations: Vec<ObligationRecord>) -> TransformationReport {
        TransformationReport::new(
            TransformIntent::Retarget,
            Vec::<IdentityRef>::new(),
            Vec::<LayerEffect>::new(),
            obligations,
        )
    }

    fn kept(report: &TransformationReport) -> Vec<ObligationRecord> {
        report.obligations.to_vec()
    }

    fn count_with_id(report: &TransformationReport, id: &str) -> usize {
        report.obligations.iter().filter(|o| &*o.id == id).count()
    }

    #[test]
    fn an_unresolved_obligation_from_either_side_is_always_present() {
        let left = report_of(vec![open("left", "from the first report")]);
        let right = report_of(vec![open("right", "from the second report")]);
        for composed in [left.compose(&right), right.compose(&left)] {
            for expected in
                [open("left", "from the first report"), open("right", "from the second report")]
            {
                assert!(composed.obligations.contains(&expected), "{}", expected.id);
            }
            assert!(!composed.refused);
        }
    }

    #[test]
    fn a_later_unresolved_record_never_deletes_a_resolved_one_with_its_key() {
        let resolved = settled("overlap", "overlap held", Some("artifact:1"));
        let failed = record(
            "overlap",
            ObligationScope::Program,
            ObligationKind::FailedCheck,
            AssumptionStatus::Contradicted,
            "overlap failed on new data",
        );
        let composed = report_of(vec![resolved.clone()]).compose(&report_of(vec![failed.clone()]));
        assert!(composed.obligations.contains(&resolved));
        assert!(composed.obligations.contains(&failed));
        assert_eq!(count_with_id(&composed, "overlap"), 2);
    }

    #[test]
    fn two_resolved_records_with_one_key_are_both_kept() {
        let first = settled("overlap", "held on the first data", Some("artifact:1"));
        let second = settled("overlap", "held on the second data", Some("artifact:2"));
        let composed = report_of(vec![first.clone()]).compose(&report_of(vec![second.clone()]));
        assert!(composed.obligations.contains(&first));
        assert!(composed.obligations.contains(&second));
        assert_eq!(count_with_id(&composed, "overlap"), 2);
    }

    #[test]
    fn an_identical_record_is_kept_once() {
        let one = report_of(vec![open("p", "same"), settled("q", "same", Some("artifact:1"))]);
        let composed = one.compose(&one);
        assert_eq!(kept(&composed), kept(&one));
    }

    #[test]
    fn unresolved_records_differing_only_in_text_collapse_to_the_earlier() {
        let first = report_of(vec![open("p", "first wording")]);
        let second = report_of(vec![open("p", "second wording")]);
        let forward = first.compose(&second);
        assert_eq!(kept(&forward), vec![open("p", "first wording")]);
        let backward = second.compose(&first);
        assert_eq!(kept(&backward), vec![open("p", "second wording")]);
    }

    #[test]
    fn unresolved_records_differing_in_kind_are_both_kept() {
        let not_run = open("p", "same wording");
        let failed = record(
            "p",
            ObligationScope::Program,
            ObligationKind::FailedCheck,
            AssumptionStatus::Contradicted,
            "same wording",
        );
        let composed = report_of(vec![not_run.clone()]).compose(&report_of(vec![failed.clone()]));
        assert!(composed.obligations.contains(&not_run));
        assert!(composed.obligations.contains(&failed));
    }

    #[test]
    fn resolved_with_evidence_discharges_and_the_unresolved_record_stays_as_lineage() {
        let unresolved = open("overlap", "overlap not yet checked");
        let discharge = settled("overlap", "overlap checked", Some("artifact:overlap-1"));
        let composed =
            report_of(vec![unresolved.clone()]).compose(&report_of(vec![discharge.clone()]));
        assert_eq!(kept(&composed).len(), 2);
        assert!(composed.obligations.contains(&unresolved));
        assert!(composed.obligations.contains(&discharge));
        assert_eq!(
            obligation_decision(false, false, true, true, true, true, true),
            ObligationDecision::AppendAsDischarge
        );
    }

    #[test]
    fn resolved_without_evidence_does_not_hide_the_unresolved_record() {
        let unresolved = open("overlap", "overlap not yet checked");
        let claimed = settled("overlap", "overlap said to hold", None);
        let empty = settled("overlap", "overlap said to hold again", Some(""));
        for resolved in [claimed, empty] {
            let composed =
                report_of(vec![unresolved.clone()]).compose(&report_of(vec![resolved.clone()]));
            assert!(composed.obligations.contains(&unresolved));
            assert!(composed.obligations.contains(&resolved));
            assert!(composed.obligations.iter().any(ObligationRecord::is_unresolved));
        }
        assert_eq!(
            obligation_decision(false, false, true, true, true, true, false),
            ObligationDecision::Append
        );
    }

    #[test]
    fn a_resolved_record_with_evidence_under_another_key_discharges_nothing() {
        let unresolved = open("overlap", "overlap not yet checked");
        let other = settled("overlap_elsewhere", "held elsewhere", Some("artifact:2"));
        let composed = report_of(vec![unresolved.clone()]).compose(&report_of(vec![other]));
        assert!(composed.obligations.contains(&unresolved));
        assert!(!discharge_valid(true, true, true, false));
    }

    #[test]
    fn one_id_under_two_scopes_refuses_the_composition_and_keeps_both_records() {
        let on_program = open("shared", "on the program");
        let on_factor = record(
            "shared",
            ObligationScope::Factor,
            ObligationKind::CheckNotRun,
            AssumptionStatus::Declared,
            "on a factor",
        );
        for composed in [
            report_of(vec![on_program.clone()]).compose(&report_of(vec![on_factor.clone()])),
            report_of(vec![on_factor.clone()]).compose(&report_of(vec![on_program.clone()])),
        ] {
            assert!(composed.refused);
            let refusal = composed.refusal.as_deref().expect("a refusal");
            assert!(refusal.contains("shared"), "{refusal}");
            assert!(refusal.contains("program") && refusal.contains("factor"), "{refusal}");
            assert!(composed.obligations.contains(&on_program));
            assert!(composed.obligations.contains(&on_factor));
            let program = composed.layer(SemanticLayer::Program).expect("program layer");
            assert!(program.effects.contains(&TransformEffect::Refused));
        }
        // The composition of a refused chain stays refused.
        let again = report_of(vec![on_program.clone()])
            .compose(&report_of(vec![on_factor]))
            .compose(&report_of(vec![]));
        assert!(again.refused);
        assert_eq!(count_with_id(&again, "shared"), 2);
    }

    #[test]
    fn bound_scopes_with_different_coordinates_are_different_keys() {
        let at = |byte: u8| ObligationScope::Bound { coordinate: digest(byte).into() };
        let make = |byte: u8| {
            record(
                "shared",
                at(byte),
                ObligationKind::CheckNotRun,
                AssumptionStatus::Declared,
                "bound premise",
            )
        };
        assert_ne!(at(1), at(2));
        assert_ne!(at(1), ObligationScope::Program);
        assert!(at(1) < at(2));
        // One coordinate: the same key, kept once.
        let same = report_of(vec![make(1)]).compose(&report_of(vec![make(1)]));
        assert_eq!(kept(&same), vec![make(1)]);
        assert!(!same.refused);
        // Two coordinates under one id cannot merge.
        let split = report_of(vec![make(1)]).compose(&report_of(vec![make(2)]));
        assert!(split.refused);
        assert_eq!(count_with_id(&split, "shared"), 2);
        assert!(split.refusal.as_deref().expect("a refusal").contains("bound:"));
        // Different ids on different coordinates are independent obligations.
        let other = record(
            "different",
            at(2),
            ObligationKind::CheckNotRun,
            AssumptionStatus::Declared,
            "bound premise",
        );
        let apart = report_of(vec![make(1)]).compose(&report_of(vec![other]));
        assert!(!apart.refused);
        assert_eq!(kept(&apart).len(), 2);
    }

    #[test]
    fn composition_in_either_association_keeps_the_same_obligations() {
        let first = report_of(vec![open("p", "one"), settled("q", "first q", Some("artifact:1"))]);
        let second = report_of(vec![open("p", "two"), open("q", "q open"), open("r", "r open")]);
        let third = report_of(vec![
            settled("q", "third q", Some("artifact:2")),
            settled("r", "third r", Some("artifact:3")),
            open("s", "s open"),
        ]);
        let left = first.compose(&second).compose(&third);
        let right = first.compose(&second.compose(&third));
        assert_eq!(kept(&left), kept(&right));
        assert_eq!(kept(&left).len(), 7);
        assert!(!left.refused && !right.refused);
    }

    #[test]
    fn argument_order_changes_only_which_text_variant_is_kept() {
        let first = report_of(vec![open("p", "a"), settled("q", "no evidence", None)]);
        let second = report_of(vec![open("q", "q open"), settled("r", "r", Some("artifact:1"))]);
        assert_eq!(kept(&first.compose(&second)), kept(&second.compose(&first)));
        let wording_a = report_of(vec![open("p", "a")]);
        let wording_b = report_of(vec![open("p", "b")]);
        assert_ne!(kept(&wording_a.compose(&wording_b)), kept(&wording_b.compose(&wording_a)));
    }

    #[test]
    fn composing_records_applies_the_report_rules_and_names_a_rebinding() {
        let report = report_of(vec![open("p", "a"), settled("p", "done", Some("artifact:1"))]);
        let again = report_of(vec![open("p", "b"), open("q", "q")]);
        let composed = report.compose(&again);
        let records =
            compose_obligation_records(report.obligations.iter().chain(again.obligations.iter()))
                .unwrap();
        assert_eq!(records, kept(&composed));

        let bound = |byte: u8| ObligationScope::Bound {
            coordinate: SemanticDigest::from_bytes([byte; 32]).into(),
        };
        let mut elsewhere = open("p", "a");
        elsewhere.scope = bound(3);
        let error = compose_obligation_records([open("p", "a"), elsewhere, open("q", "q")].iter())
            .unwrap_err();
        assert_eq!(error.ids, vec![Arc::<str>::from("p")]);
    }

    fn quantity_at(
        population: &str,
        units: &str,
        horizon: u32,
    ) -> crate::quantity::ScientificQuantity {
        crate::quantity::ScientificQuantity {
            variable_id: "schema.outcome".into(),
            variable_name: "outcome".into(),
            role: crate::quantity::QuantityRole::Outcome,
            units: units.into(),
            population_id: population.into(),
            regime_id: "observational".into(),
            horizon,
            functional_id: "mean".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    #[test]
    fn a_conflict_names_the_components_in_which_the_bindings_disagree() {
        use crate::obligation::{ObligationComponent, ObligationCoordinate};
        let bound = |q: &crate::quantity::ScientificQuantity| {
            let mut r = open("p", "premise");
            r.scope = ObligationScope::Bound { coordinate: ObligationCoordinate::of(q, "step") };
            r
        };
        let base = quantity_at("adults", "mg", 1);
        let cases = [
            (quantity_at("adults", "mg", 2), vec![ObligationComponent::Horizon]),
            (quantity_at("children", "mg", 1), vec![ObligationComponent::Population]),
            (quantity_at("adults", "g", 1), vec![ObligationComponent::Units]),
            (
                quantity_at("children", "g", 3),
                vec![
                    ObligationComponent::Population,
                    ObligationComponent::Units,
                    ObligationComponent::Horizon,
                ],
            ),
        ];
        for (other, expected) in cases {
            let records = [bound(&base), bound(&other)];
            assert!(compose_obligation_records(records.iter()).is_err());
            assert_eq!(
                obligation_binding_disagreements(records.iter()),
                vec![(Arc::<str>::from("p"), expected)]
            );
        }
        // Identical coordinates do not conflict and report nothing.
        let same = [bound(&base), bound(&base)];
        assert!(compose_obligation_records(same.iter()).is_ok());
        assert!(obligation_binding_disagreements(same.iter()).is_empty());
    }

    #[test]
    fn the_obligation_rules_over_flags() {
        for same_id in [false, true] {
            for same_key in [false, true] {
                assert_eq!(obligation_conflict(same_id, same_key), same_id && !same_key);
            }
        }
        for bits in 0u8..16 {
            let [a, b, c, d] = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0];
            assert_eq!(discharge_valid(a, b, c, d), a && b && c && d);
        }
        // A conflict wins over every other flag.
        assert_eq!(
            obligation_decision(true, true, true, false, false, true, true),
            ObligationDecision::Conflict
        );
        assert_eq!(
            obligation_decision(false, false, true, false, true, false, true),
            ObligationDecision::Conflict
        );
        // A new key under a new id is appended.
        assert_eq!(
            obligation_decision(false, false, false, false, false, false, true),
            ObligationDecision::Append
        );
        // An unresolved record repeating a recorded one except in wording shares its id and key and
        // is skipped.
        assert_eq!(
            obligation_decision(false, true, true, true, false, true, false),
            ObligationDecision::Skip
        );
    }

    fn has(intent: TransformIntent, layer: SemanticLayer, effect: TransformEffect) -> bool {
        intent_effects(intent)
            .iter()
            .any(|entry| entry.layer == layer && entry.effects.contains(&effect))
    }

    #[test]
    fn intent_effects_keep_or_refuse_standing_by_the_change_each_intent_makes() {
        use SemanticLayer::{
            Data, Execution, Identification, Inference, Program, Results, Support, Target,
        };
        use TransformEffect::{
            Invalidates, Preserves, Refused, RequiresReestimation, RequiresReidentification,
            Weakens,
        };
        let display = [TransformIntent::DisplayPrecision, TransformIntent::FilterDisplay];
        for intent in display {
            assert!(has(intent, Target, Preserves));
            assert!(has(intent, Identification, Preserves));
            assert!(has(intent, Program, Preserves));
            assert!(has(intent, Results, Weakens));
            assert!(!has(intent, Identification, Invalidates));
            assert!(!has(intent, Results, Preserves));
            assert!(!has(intent, Program, Refused));
        }
        assert_eq!(
            intent_effects(TransformIntent::DisplayPrecision),
            intent_effects(TransformIntent::FilterDisplay)
        );
        let data = TransformIntent::CompatibleDataReplace;
        assert!(has(data, Identification, Preserves));
        assert!(has(data, Data, Invalidates));
        assert!(has(data, Support, Invalidates) && has(data, Support, RequiresReestimation));
        assert!(has(data, Results, Invalidates));
        assert!(!has(data, Target, Invalidates));
        let retarget = TransformIntent::Retarget;
        assert!(has(retarget, Target, Invalidates));
        assert!(has(retarget, Identification, Preserves));
        assert!(has(retarget, Data, Preserves));
        assert!(has(retarget, Program, Invalidates));
        assert!(has(retarget, Results, Invalidates));
        assert!(!has(retarget, Identification, RequiresReidentification));
        for intent in [TransformIntent::FilterPopulation, TransformIntent::NewConditionalQuery] {
            assert!(has(intent, Identification, RequiresReidentification));
            assert!(has(intent, Target, Invalidates));
            assert!(has(intent, Results, Invalidates));
            assert!(!has(intent, Identification, Preserves));
        }
        let graph = TransformIntent::ChangeGraph;
        assert!(has(graph, Identification, RequiresReidentification));
        assert!(has(graph, Identification, Invalidates));
        assert!(has(graph, Program, Invalidates));
        assert!(!has(graph, Identification, Preserves));
        for intent in [TransformIntent::ChangePrior, TransformIntent::RefitMechanism] {
            assert!(has(intent, Identification, Preserves));
            assert!(has(intent, Inference, Invalidates));
            assert!(has(intent, Inference, RequiresReestimation));
            assert!(has(intent, Results, Invalidates));
        }
        let policy = TransformIntent::ChangePhysicalPolicy;
        assert!(has(policy, Identification, Preserves));
        assert!(has(policy, Program, Preserves));
        assert!(has(policy, Execution, Invalidates));
        assert!(!has(policy, Results, Invalidates));
        let average = TransformIntent::AverageUnweightedClass;
        assert!(has(average, Identification, Refused));
        assert!(has(average, Program, Refused));
        assert!(has(average, Results, Refused));
        assert!(!has(average, Results, Preserves));
        for intent in [
            TransformIntent::SpecializeMechanism,
            TransformIntent::ReviseMechanismStructure,
            TransformIntent::SupersedeMechanism,
            TransformIntent::RetireMechanism,
        ] {
            assert!(has(intent, Program, Invalidates), "{intent:?}");
            assert!(has(intent, Results, Invalidates), "{intent:?}");
            assert!(!has(intent, Identification, Refused), "{intent:?}");
        }
        assert!(has(TransformIntent::RetireMechanism, Identification, Invalidates));
        assert!(!has(TransformIntent::RetireMechanism, Identification, RequiresReidentification));
    }

    #[test]
    fn refused_on_handle_records_the_refusal_without_erasing_other_layers() {
        let report = TransformationReport::new(
            TransformIntent::Retarget,
            [],
            intent_effects(TransformIntent::Retarget).iter().cloned(),
            [],
        );
        assert!(!report.refused);
        let refused = report.refused_on_handle("transform.handle_refused");
        assert!(refused.refused);
        assert_eq!(refused.refusal.as_deref(), Some("transform.handle_refused"));
        for layer in [SemanticLayer::Program, SemanticLayer::Results] {
            let effects = refused.layer(layer).expect("refused layer").effects.as_ref();
            assert!(effects.contains(&TransformEffect::Refused), "{layer:?}");
            assert!(
                effects.contains(&TransformEffect::Invalidates),
                "{layer:?} kept its invalidation"
            );
        }
        let identification = refused.layer(SemanticLayer::Identification).expect("identification");
        assert!(identification.effects.contains(&TransformEffect::Preserves));
        assert!(!identification.effects.contains(&TransformEffect::Refused));
        assert!(refused.layer(SemanticLayer::Data).is_some_and(|layer| {
            layer.effects.contains(&TransformEffect::Preserves)
                && !layer.effects.contains(&TransformEffect::Refused)
        }));
    }

    #[test]
    fn records_differing_only_in_source_compose_to_one_order() {
        let record = |source| {
            ObligationRecord::new(
                "overlap",
                ObligationScope::Program,
                source,
                ObligationKind::EmpiricalDiagnostic,
                AssumptionStatus::Supported,
                "checked",
            )
        };
        let user = record(AssumptionSource::UserDeclared);
        let artifact = record(AssumptionSource::Artifact);
        let forward = compose_obligation_records([&user, &artifact]).expect("one binding");
        let backward = compose_obligation_records([&artifact, &user]).expect("one binding");
        assert_eq!(forward.len(), 2, "both resolved records are kept");
        assert_eq!(forward, backward, "the order of equal-keyed records follows content");
        assert!(matches!(forward[0].source, AssumptionSource::UserDeclared));
    }

    #[test]
    fn layer_entries_of_one_layer_report_in_one_order() {
        let input = [IdentityRef::new(IdentityDomain::Program, digest(1))];
        let preserves = LayerEffect::new(SemanticLayer::Data, [TransformEffect::Preserves]);
        let weakens = LayerEffect::new(SemanticLayer::Data, [TransformEffect::Weakens]);
        let forward = TransformationReport::new(
            TransformIntent::DisplayPrecision,
            input,
            [preserves.clone(), weakens.clone()],
            [],
        );
        let backward = TransformationReport::new(
            TransformIntent::DisplayPrecision,
            input,
            [weakens, preserves],
            [],
        );
        assert_eq!(forward.layer_effects, backward.layer_effects);
    }
}
