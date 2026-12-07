//! Classification of a revision from the semantic coordinates of the two versions.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use antecedent_core::named_variants;

use super::lineage::RevisionOperation;
use crate::mechanism_composition::{LatentCauseDeclaration, MechanismDeclaration};
use crate::quantity::ScientificQuantity;
use crate::transform::{TransformEffect, TransformIntent};

/// What a revision changed, by the coordinate it changed.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum RevisionClass {
    /// Every coordinate agrees: the revision is another statistical realization (new
    /// fit, new evidence) of the same mechanism. Identification is preserved.
    StatisticalRealization,
    /// The intervention or regime of the output or of a parent changed.
    Intervention,
    /// Another coordinate of the quantity changed: its conditioning events, units,
    /// functional or scale.
    Context,
    /// The population of the output or of a parent changed.
    Population,
    /// The horizon of the output or of a parent changed.
    Horizon,
    /// The structure changed: the output variable, the parent set, the conditioning
    /// set or the shared latent causes.
    Structure,
}

named_variants! {
    RevisionClass {
        StatisticalRealization => "statistical_realization",
        Intervention => "intervention",
        Context => "context",
        Population => "population",
        Horizon => "horizon",
        Structure => "structure",
    }
}

impl RevisionClass {
    /// The transformation effect of this class: a statistical realization asks for
    /// re-estimation only, every other class for re-identification.
    #[must_use]
    pub const fn effect(self) -> TransformEffect {
        match self {
            Self::StatisticalRealization => TransformEffect::RequiresReestimation,
            Self::Intervention
            | Self::Context
            | Self::Population
            | Self::Horizon
            | Self::Structure => TransformEffect::RequiresReidentification,
        }
    }
}

/// The classes of one revision. Several classes can apply at once.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RevisionClassification {
    classes: Vec<RevisionClass>,
    retired: bool,
}

impl RevisionClassification {
    fn from_classes(classes: impl IntoIterator<Item = RevisionClass>) -> Self {
        let mut classes: Vec<RevisionClass> = classes.into_iter().collect();
        classes.sort_unstable();
        classes.dedup();
        if classes.is_empty() {
            classes.push(RevisionClass::StatisticalRealization);
        }
        Self { classes, retired: false }
    }

    /// The classes, sorted and distinct. Never empty for a revision; empty for a
    /// retirement.
    #[must_use]
    pub fn classes(&self) -> &[RevisionClass] {
        &self.classes
    }

    /// Whether `class` applies.
    #[must_use]
    pub fn has(&self, class: RevisionClass) -> bool {
        self.classes.contains(&class)
    }

    /// Whether the revision is a retirement.
    #[must_use]
    pub const fn is_retirement(&self) -> bool {
        self.retired
    }

    /// Whether the revision is a statistical realization and nothing else.
    #[must_use]
    pub fn is_statistical_realization_only(&self) -> bool {
        !self.retired && self.classes == [RevisionClass::StatisticalRealization]
    }

    /// Whether an identification derivation must be rederived: some class other than
    /// a statistical realization applies.
    #[must_use]
    pub fn requires_reidentification(&self) -> bool {
        self.classes.iter().any(|c| c.effect() == TransformEffect::RequiresReidentification)
    }

    /// The transformation effects, sorted and distinct: a retirement invalidates; any
    /// other revision carries the effect of each of its classes.
    #[must_use]
    pub fn effects(&self) -> Vec<TransformEffect> {
        if self.retired {
            return vec![TransformEffect::Invalidates];
        }
        let mut effects: Vec<TransformEffect> = self.classes.iter().map(|c| c.effect()).collect();
        effects.sort_unstable();
        effects.dedup();
        effects
    }
}

/// The classification of retiring a version: it invalidates what rests on it.
#[must_use]
pub const fn classify_retirement() -> RevisionClassification {
    RevisionClassification { classes: Vec::new(), retired: true }
}

fn condition_pairs(q: &ScientificQuantity) -> BTreeSet<(&str, &str)> {
    q.conditioning.iter().map(|c| (c.variable_id.as_str(), c.value_id.as_str())).collect()
}

/// The classes of the difference between two coordinates of one variable.
fn coordinate_classes(
    previous: &ScientificQuantity,
    next: &ScientificQuantity,
    out: &mut Vec<RevisionClass>,
) {
    if previous.variable_id != next.variable_id || previous.role != next.role {
        out.push(RevisionClass::Structure);
        return;
    }
    if previous.regime_id != next.regime_id {
        out.push(RevisionClass::Intervention);
    }
    if previous.population_id != next.population_id {
        out.push(RevisionClass::Population);
    }
    if previous.horizon != next.horizon {
        out.push(RevisionClass::Horizon);
    }
    if previous.units != next.units
        || previous.functional_id != next.functional_id
        || previous.transform_id != next.transform_id
        || condition_pairs(previous) != condition_pairs(next)
    {
        out.push(RevisionClass::Context);
    }
}

fn latent_set(latents: &[LatentCauseDeclaration]) -> BTreeSet<(String, BTreeSet<String>)> {
    latents
        .iter()
        .map(|l| (l.latent_id.clone(), l.shared_with_variable_ids.iter().cloned().collect()))
        .collect()
}

/// The parents of a declaration grouped by variable.
fn by_variable(d: &MechanismDeclaration) -> BTreeMap<&str, Vec<&ScientificQuantity>> {
    let mut map: BTreeMap<&str, Vec<&ScientificQuantity>> = BTreeMap::new();
    for parent in &d.parents {
        map.entry(parent.variable_id.as_str()).or_default().push(parent);
    }
    map
}

/// Classify the revision from `previous` to `next` by their semantic coordinates.
///
/// * the output coordinate is compared dimension by dimension: regime
///   ([`RevisionClass::Intervention`]), population, horizon, and the remaining
///   coordinates ([`RevisionClass::Context`]); another variable or role is
///   [`RevisionClass::Structure`];
/// * the parents are matched by variable; a parent present on one side only, a
///   different conditioning set or different shared latent causes are
///   [`RevisionClass::Structure`], and a parent whose coordinate moved contributes the
///   class of that dimension;
/// * when every coordinate agrees the revision is a
///   [`RevisionClass::StatisticalRealization`], whatever fit or evidence it carries.
///
/// A change of origin (fitted, external, declared) changes the estimate, not the
/// coordinate, so it is a statistical realization.
#[must_use]
pub fn classify_revision(
    previous: &MechanismDeclaration,
    next: &MechanismDeclaration,
) -> RevisionClassification {
    let mut classes = Vec::new();
    coordinate_classes(&previous.output, &next.output, &mut classes);
    let before = by_variable(previous);
    let after = by_variable(next);
    let variables: BTreeSet<&str> = before.keys().chain(after.keys()).copied().collect();
    for variable in variables {
        match (before.get(variable), after.get(variable)) {
            (Some(a), Some(b)) => {
                if a.len() != b.len() {
                    classes.push(RevisionClass::Structure);
                }
                for (x, y) in a.iter().zip(b.iter()) {
                    coordinate_classes(x, y, &mut classes);
                }
            }
            _ => classes.push(RevisionClass::Structure),
        }
    }
    let conditioning = |d: &MechanismDeclaration| -> BTreeSet<String> {
        d.conditioning_variable_ids.iter().cloned().collect()
    };
    if conditioning(previous) != conditioning(next)
        || latent_set(&previous.latent_causes) != latent_set(&next.latent_causes)
    {
        classes.push(RevisionClass::Structure);
    }
    RevisionClassification::from_classes(classes)
}

/// The transformation intent a revision reports under.
///
/// A refit that changes nothing but the realization is [`TransformIntent::RefitMechanism`];
/// one that changes structure is [`TransformIntent::ReviseMechanismStructure`]; one that
/// moves only the context coordinates is [`TransformIntent::SpecializeMechanism`].
/// Introducing, adding an alternative and merging revise the structure of the set of
/// mechanisms.
#[must_use]
pub fn revision_intent(
    operation: &RevisionOperation,
    classification: &RevisionClassification,
) -> TransformIntent {
    match operation {
        RevisionOperation::Refit if classification.is_statistical_realization_only() => {
            TransformIntent::RefitMechanism
        }
        RevisionOperation::Refit | RevisionOperation::Specialize { .. }
            if !classification.has(RevisionClass::Structure) =>
        {
            TransformIntent::SpecializeMechanism
        }
        RevisionOperation::Supersede { .. } => TransformIntent::SupersedeMechanism,
        RevisionOperation::Retire => TransformIntent::RetireMechanism,
        _ => TransformIntent::ReviseMechanismStructure,
    }
}
