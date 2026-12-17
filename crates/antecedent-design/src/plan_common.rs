//! Arrival and candidate checks shared by the evidence planners.
//!
//! The z-transport planner and the study planner both freeze a base catalog,
//! propose regimes as a catalog delta, and later accept a real catalog in which
//! the proposed evidence arrived. These checks are the one implementation of
//! "the base is preserved", "the proposed regime arrived with exactly the
//! proposed shape" and "a proposed level lies in its declared domain"; each
//! planner maps the message into its own typed error.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use std::sync::Arc;

use antecedent_core::{
    EvidenceCatalog, EvidenceCatalogDelta, EvidenceKind, EvidenceRegime, InterventionAssignment,
    RegimeKind, VariableDomain, VariableId,
};

/// Raw ids of `variables`, ascending and comma-joined: the order-independent text of a variable
/// list in labels, contract ids and receipts (repeats are kept).
pub(crate) fn id_list(variables: &[VariableId]) -> String {
    let ids =
        antecedent_core::canonical_order::multiset(variables.iter().map(|v| v.raw()).collect());
    ids.iter().map(ToString::to_string).collect::<Vec<_>>().join(",")
}

/// An item carried through an ordering without taking part in it: every two carried items
/// compare equal, so the key it travels with must hold everything that distinguishes it. Two
/// items with equal keys are then interchangeable, and no listing order can reach the result.
pub(crate) struct Carried<T>(pub T);

impl<T> PartialEq for Carried<T> {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl<T> Eq for Carried<T> {}

impl<T> PartialOrd for Carried<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for Carried<T> {
    fn cmp(&self, _: &Self) -> std::cmp::Ordering {
        std::cmp::Ordering::Equal
    }
}

/// The least value that occurs twice in `values`, for naming the repeat a keyed ordering
/// refused. The multiset order puts equal values side by side, so the listing order never
/// decides which repeat is named.
pub(crate) fn first_repeat<K: Ord>(values: impl IntoIterator<Item = K>) -> Option<K> {
    let ordered = antecedent_core::canonical_order::multiset(values.into_iter().collect());
    let mut ordered = ordered.into_iter().peekable();
    while let Some(value) = ordered.next() {
        if ordered.peek() == Some(&value) {
            return Some(value);
        }
    }
    None
}

/// A refusal of an artifact under the registered reason `code`: the message is `detail: message`.
pub(crate) fn refused_with(
    code: &'static str,
    detail: &str,
    message: impl std::fmt::Display,
) -> antecedent_io_core::error::IoError {
    antecedent_io_core::error::IoError::Refused { code, message: format!("{detail}: {message}") }
}

/// The variables with the raw ids `raw`, in order.
pub(crate) fn variable_ids(raw: &[u32]) -> Arc<[VariableId]> {
    raw.iter().copied().map(VariableId::from_raw).collect()
}

/// Every proposed regime is present in `actual` as available evidence with
/// exactly the proposed kind, population, interventions, levels, measured set,
/// conditioning, sampling selection, law origin and availability, and is bound
/// to some provider snapshot. A selected-sample law or a fitted-model artifact
/// is therefore never the proposed regime unless it was proposed.
pub(crate) fn validate_actual_delta(
    delta: &EvidenceCatalogDelta,
    actual: &EvidenceCatalog,
) -> Result<(), String> {
    for expected in delta.proposed_regimes.iter() {
        let Some(found) = actual.regimes.iter().find(|r| r.id == expected.id) else {
            return Err(format!("arriving catalog lacks proposed regime {}", expected.id.raw()));
        };
        if found.evidence_kind != EvidenceKind::Available
            || found.kind != expected.kind
            || found.population != expected.population
            || !same_vars(&found.interventions, &expected.interventions)
            || !same_assignments(&found.intervention_values, &expected.intervention_values)
            || !same_vars(&found.measured, &expected.measured)
            || !same_vars(&found.conditioned_on, &expected.conditioned_on)
            || found.selection != expected.selection
            || found.origin != expected.origin
            || found.distribution != expected.distribution
        {
            return Err(format!("arriving regime {} differs from proposal", expected.id.raw()));
        }
        if !actual.bindings.iter().any(|b| b.regime == found.id) {
            return Err("arriving regime has no provider binding".into());
        }
    }
    Ok(())
}

/// `actual` keeps every environment, regime and binding of `base` unchanged.
pub(crate) fn validate_base_preserved(
    base: &EvidenceCatalog,
    actual: &EvidenceCatalog,
) -> Result<(), String> {
    if base.environments != actual.environments || base.target_sampling != actual.target_sampling {
        return Err("arrival catalog does not preserve the proposal base catalog".into());
    }
    for regime in base.regimes.iter() {
        if !actual.regimes.contains(regime) {
            return Err(format!("base regime {} changed or disappeared", regime.id.raw()));
        }
    }
    for binding in base.bindings.iter() {
        if !actual.bindings.contains(binding) {
            return Err("base provider binding changed or disappeared".into());
        }
    }
    Ok(())
}

/// Every declared level of an experimental regime names each intervention once
/// and lies in the domain its population declares for that variable.
pub(crate) fn valid_intervention_values(
    catalog: &EvidenceCatalog,
    regime: &EvidenceRegime,
) -> bool {
    if regime.kind == RegimeKind::Experimental
        && regime.intervention_values.len() != regime.interventions.len()
    {
        return false;
    }
    let Some(environment) = catalog.environments.iter().find(|e| e.identity == regime.population)
    else {
        return false;
    };
    regime.intervention_values.iter().all(|assignment| {
        let Some(coordinate) =
            environment.variables.iter().find(|c| c.variable == assignment.variable)
        else {
            return false;
        };
        let Some(value) = assignment.value.as_f64() else { return false };
        match coordinate.domain {
            VariableDomain::Unspecified | VariableDomain::Continuous => value.is_finite(),
            // These are discrete domain membership checks: approximate equality
            // would admit values that are not members of the declared support.
            VariableDomain::Binary => value == 0.0 || value.to_bits() == 1.0_f64.to_bits(),
            VariableDomain::Count => value >= 0.0 && value.fract() == 0.0,
            VariableDomain::Categorical { cardinality } => {
                value >= 0.0 && value < f64::from(cardinality) && value.fract() == 0.0
            }
        }
    })
}

/// Equal intervention levels, independent of order.
pub(crate) fn same_assignments(a: &[InterventionAssignment], b: &[InterventionAssignment]) -> bool {
    a.len() == b.len()
        && a.iter().all(|x| {
            b.iter().any(|y| {
                x.variable == y.variable
                    && antecedent_core::same_intervention_level(&x.value, &y.value)
            })
        })
}

/// Equal variable sets, independent of order.
pub(crate) fn same_vars(a: &[VariableId], b: &[VariableId]) -> bool {
    a.iter().collect::<BTreeSet<_>>() == b.iter().collect::<BTreeSet<_>>()
}

#[cfg(test)]
mod identity_site_tests {
    use super::*;

    fn ids(raw: &[u32]) -> Vec<VariableId> {
        raw.iter().map(|&r| VariableId::from_raw(r)).collect()
    }

    /// `id_list` is a multiset text: every ordering of a list gives one text, a repeat
    /// changes it, and the comma between decimal ids keeps two different lists apart.
    #[test]
    fn identity_site_id_list_is_an_injective_multiset_text() {
        let base = id_list(&ids(&[3, 1, 2]));
        for order in [[1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 2, 1]] {
            assert_eq!(base, id_list(&ids(&order)));
        }
        assert_ne!(base, id_list(&ids(&[1, 2, 3, 3])));
        assert_ne!(base, id_list(&ids(&[1, 2])));
        assert_ne!(id_list(&ids(&[1, 23])), id_list(&ids(&[12, 3])));
        assert_ne!(id_list(&ids(&[])), id_list(&ids(&[0])));
    }
}
