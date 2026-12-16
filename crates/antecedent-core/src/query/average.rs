//! Query submodule.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use crate::canonical_encode::{CanonicalEncode, encode_variable_set};
use crate::identity::CanonicalWriter;
use crate::ids::VariableId;
use crate::intervention::Intervention;
use crate::value::Value;

use super::TargetPopulation;
use super::error::QueryError;
use super::functional::OutcomeFunctional;

/// Average treatment effect (ATE / ATT-style) query.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub struct AverageEffectQuery {
    /// Treatment variable.
    pub treatment: VariableId,
    /// Outcome variable.
    pub outcome: VariableId,
    /// Optional effect modifiers .
    pub effect_modifiers: Arc<[VariableId]>,
    /// Control intervention level (typically treatment = 0).
    pub control: Intervention,
    /// Active intervention level (typically treatment = 1).
    pub active: Intervention,
    /// Target population.
    pub target_population: TargetPopulation,
    /// Outcome functional (mean or exceedance). Identification is unchanged.
    pub outcome_functional: OutcomeFunctional,
}

/// Every field is written. `effect_modifiers` is a conditioning set and is
/// encoded in ascending id order.
impl CanonicalEncode for AverageEffectQuery {
    fn encode(&self, writer: &mut CanonicalWriter) {
        self.treatment.encode(writer);
        self.outcome.encode(writer);
        encode_variable_set(writer, &self.effect_modifiers);
        self.control.encode(writer);
        self.active.encode(writer);
        self.target_population.encode(writer);
        self.outcome_functional.encode(writer);
    }
}

impl AverageEffectQuery {
    /// Full constructor (required outside this crate because the type is `#[non_exhaustive]`).
    #[must_use]
    pub fn new(
        treatment: VariableId,
        outcome: VariableId,
        effect_modifiers: impl Into<Arc<[VariableId]>>,
        control: Intervention,
        active: Intervention,
        target_population: TargetPopulation,
    ) -> Self {
        Self {
            treatment,
            outcome,
            effect_modifiers: effect_modifiers.into(),
            control,
            active,
            target_population,
            outcome_functional: OutcomeFunctional::Mean,
        }
    }

    /// ATE for binary treatment coded as 0/1 on `treatment`.
    ///
    /// # Examples
    ///
    /// ```
    /// use antecedent_core::{AverageEffectQuery, VariableId};
    ///
    /// let q = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    /// assert_eq!(q.treatment, VariableId::from_raw(0));
    /// ```
    #[must_use]
    pub fn binary_ate(treatment: VariableId, outcome: VariableId) -> Self {
        Self::new(
            treatment,
            outcome,
            Arc::from([]),
            Intervention::set(treatment, Value::f64(0.0)),
            Intervention::set(treatment, Value::f64(1.0)),
            TargetPopulation::AllObserved,
        )
    }

    /// ATE with explicit control/active float levels.
    #[must_use]
    pub fn with_levels(
        treatment: VariableId,
        outcome: VariableId,
        control_level: f64,
        active_level: f64,
    ) -> Self {
        Self {
            treatment,
            outcome,
            effect_modifiers: Arc::from([]),
            control: Intervention::set(treatment, Value::f64(control_level)),
            active: Intervention::set(treatment, Value::f64(active_level)),
            target_population: TargetPopulation::AllObserved,
            outcome_functional: OutcomeFunctional::Mean,
        }
    }

    /// Attach effect modifiers (IDs already resolved).
    #[must_use]
    pub fn with_effect_modifiers(mut self, modifiers: impl Into<Arc<[VariableId]>>) -> Self {
        self.effect_modifiers = modifiers.into();
        self
    }

    /// Set target population.
    #[must_use]
    pub fn with_target_population(mut self, population: TargetPopulation) -> Self {
        self.target_population = population;
        self
    }

    /// Set the outcome functional. Identification uses the same adjustment set.
    #[must_use]
    pub fn with_outcome_functional(mut self, functional: OutcomeFunctional) -> Self {
        self.outcome_functional = functional;
        self
    }

    /// Validate that interventions target the treatment variable.
    ///
    /// # Errors
    ///
    /// Returns [`QueryError`] when interventions are inconsistent.
    pub fn validate(&self) -> Result<(), QueryError> {
        if self.treatment == self.outcome {
            return Err(QueryError::TreatmentEqualsOutcome { id: self.treatment });
        }
        for intervention in [&self.control, &self.active] {
            intervention.validate().map_err(|error| {
                QueryError::InvalidIntervention(super::fault::InterventionFault::Rejected(error))
            })?;
        }
        let control_var =
            self.control.primary_variable().ok_or(QueryError::AmbiguousInterventionTarget)?;
        if control_var != self.treatment {
            return Err(QueryError::InterventionVariableMismatch {
                expected: self.treatment,
                got: control_var,
            });
        }
        let active_var =
            self.active.primary_variable().ok_or(QueryError::AmbiguousInterventionTarget)?;
        if active_var != self.treatment {
            return Err(QueryError::InterventionVariableMismatch {
                expected: self.treatment,
                got: active_var,
            });
        }
        if self.effect_modifiers.iter().any(|m| *m == self.treatment || *m == self.outcome) {
            return Err(QueryError::ModifierOverlapsTreatmentOrOutcome);
        }
        self.target_population.validate()?;
        self.outcome_functional.validate()?;
        Ok(())
    }
}

#[cfg(test)]
mod identity_admission_tests {
    use super::*;

    #[test]
    fn modifier_multiset_and_active_level_survive_query_admission() {
        let treatment = VariableId::from_raw(0);
        let outcome = VariableId::from_raw(1);
        let a = VariableId::from_raw(2);
        let b = VariableId::from_raw(3);
        let modifiers = [vec![], vec![a], vec![a, b], vec![b, a], vec![a, a], vec![treatment]];
        let mut cases = Vec::new();
        for values in modifiers {
            for active in [1.0_f64, 2.0] {
                let query = AverageEffectQuery::with_levels(treatment, outcome, 0.0, active)
                    .with_effect_modifiers(values.clone());
                let expected = if values.contains(&treatment) {
                    Err("modifier overlap")
                } else {
                    let mut key = values.clone();
                    key.sort_unstable();
                    Ok((key, active.to_bits()))
                };
                cases.push((query, expected));
            }
        }
        crate::identity_collection_laws::compare_admission_cases(&cases, |query| {
            match query.validate() {
                Ok(()) => {
                    let mut writer = CanonicalWriter::new("average.admission.test");
                    query.encode(&mut writer);
                    Ok(writer.finish())
                }
                Err(QueryError::ModifierOverlapsTreatmentOrOutcome) => Err("modifier overlap"),
                Err(_) => Err("other"),
            }
        });
    }
}
