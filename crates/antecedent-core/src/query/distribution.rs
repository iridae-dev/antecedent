//! Query submodule.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::fault::InterventionFault;
use std::sync::Arc;

use crate::canonical_encode::{
    CanonicalEncode, count, encode_list, encode_variable_set, encode_variables,
};
use crate::identity::CanonicalWriter;
use crate::ids::VariableId;
use crate::intervention::Intervention;
use crate::value::Value;

use super::TargetPopulation;
use super::error::QueryError;

#[derive(Clone, Debug, PartialEq)]
/// Interventional distribution query P(Y | do(...), Z).
///
/// Distinct from [`ChangeAttributionQuery`](super::ChangeAttributionQuery) (population/period change attribution).
/// Identify via ID (empty conditioning) or IDC (nonempty conditioning);
/// GCM sampling remains available via `sample_interventional_distribution`.
pub struct InterventionalDistributionQuery {
    /// Outcome variable(s) whose interventional distribution is requested.
    pub outcomes: Arc<[VariableId]>,
    /// Interventions defining the `do(...)` world.
    pub interventions: Arc<[Intervention]>,
    /// Observational conditioning set Z for `P(Y | do(X), Z)` (empty = unconditional).
    pub conditioning: Arc<[VariableId]>,
    /// Target population.
    pub target_population: TargetPopulation,
}

/// Every field is written. `outcomes` index the result and keep their order;
/// `interventions` keep their declared order; `conditioning` is a set and is
/// encoded in ascending id order.
impl CanonicalEncode for InterventionalDistributionQuery {
    fn encode(&self, writer: &mut CanonicalWriter) {
        encode_variables(writer, &self.outcomes);
        encode_list(writer, &self.interventions);
        encode_variable_set(writer, &self.conditioning);
        self.target_population.encode(writer);
    }
}

impl InterventionalDistributionQuery {
    /// Single-outcome interventional distribution under the given interventions.
    #[must_use]
    pub fn new(outcome: VariableId, interventions: impl Into<Arc<[Intervention]>>) -> Self {
        Self {
            outcomes: Arc::from([outcome]),
            interventions: interventions.into(),
            conditioning: Arc::from([]),
            target_population: TargetPopulation::AllObserved,
        }
    }

    /// Multiple outcomes.
    #[must_use]
    pub fn with_outcomes(mut self, outcomes: impl Into<Arc<[VariableId]>>) -> Self {
        self.outcomes = outcomes.into();
        self
    }

    /// Observational conditioning set for IDC (`P(Y | do(X), Z)`).
    #[must_use]
    pub fn with_conditioning(mut self, conditioning: impl Into<Arc<[VariableId]>>) -> Self {
        self.conditioning = conditioning.into();
        self
    }

    /// Set target population.
    #[must_use]
    pub fn with_target_population(mut self, population: TargetPopulation) -> Self {
        self.target_population = population;
        self
    }

    /// Validate outcomes, interventions, and conditioning.
    ///
    /// # Errors
    ///
    /// Empty outcomes, invalid interventions, an intervened outcome, or
    /// conditioning overlap.
    pub fn validate(&self) -> Result<(), QueryError> {
        // Walk every sequence leaf without materializing a target vector for
        // each outcome or conditioning variable.
        fn targets(iv: &Intervention, variable: VariableId) -> bool {
            match iv {
                Intervention::Sequence(sequence) => {
                    sequence.steps.iter().any(|step| targets(&step.intervention, variable))
                }
                other => other.primary_variable() == Some(variable),
            }
        }
        if self.outcomes.is_empty() {
            return Err(QueryError::EmptyDistributionOutcomes);
        }
        for iv in self.interventions.iter() {
            iv.validate()
                .map_err(|e| QueryError::InvalidIntervention(InterventionFault::Rejected(e)))?;
        }
        for &y in self.outcomes.iter() {
            if self.interventions.iter().any(|iv| targets(iv, y)) {
                return Err(QueryError::OutcomeIsInterventionTarget { id: y });
            }
        }
        for &z in self.conditioning.iter() {
            if self.outcomes.contains(&z) {
                return Err(QueryError::ConditioningOverlapsOutcomeOrIntervention);
            }
            if self.interventions.iter().any(|iv| targets(iv, z)) {
                return Err(QueryError::ConditioningOverlapsOutcomeOrIntervention);
            }
        }
        self.target_population.validate()?;
        Ok(())
    }
}

/// Path-specific effect / contribution query.
///
/// Prefer this over overloading [`MediationQuery`](super::MediationQuery). Path *contribution*
/// attribution is available via GCM `path_decompose`; path-restricted natural
/// effects identify/estimate via the ID family (`path_specific.natural`) and
/// `functional.effect` plug-in estimation.
#[derive(Clone, Debug, PartialEq)]
pub struct PathSpecificEffectQuery {
    /// Treatment / source variable.
    pub treatment: VariableId,
    /// Outcome variable.
    pub outcome: VariableId,
    /// Intermediate nodes constraining the path set (`empty` = all directed paths).
    pub path_nodes: Arc<[VariableId]>,
    /// Control intervention level.
    pub control: Intervention,
    /// Active intervention level.
    pub active: Intervention,
    /// Target population.
    pub target_population: TargetPopulation,
    /// Maximum number of paths to enumerate.
    pub max_paths: usize,
    /// Maximum path length (edges).
    pub max_len: usize,
}

/// Every field is written. Static identification treats `path_nodes` as a filter,
/// while the temporal route reads them as a causal chain in declared order.
/// The enumeration caps change which paths are summed.
impl CanonicalEncode for PathSpecificEffectQuery {
    fn encode(&self, writer: &mut CanonicalWriter) {
        self.treatment.encode(writer);
        self.outcome.encode(writer);
        // Version the path encoding: old identities sorted these nodes and
        // cannot certify which temporal chain the caller declared.
        writer.word(0x7061_7468_5f76_3200);
        encode_variables(writer, &self.path_nodes);
        self.control.encode(writer);
        self.active.encode(writer);
        self.target_population.encode(writer);
        writer.word(count(self.max_paths)).word(count(self.max_len));
    }
}

impl PathSpecificEffectQuery {
    /// Binary 0/1 treatment contrast with all directed paths and default limits.
    #[must_use]
    pub fn binary(treatment: VariableId, outcome: VariableId) -> Self {
        Self {
            treatment,
            outcome,
            path_nodes: Arc::from([]),
            control: Intervention::set(treatment, Value::f64(0.0)),
            active: Intervention::set(treatment, Value::f64(1.0)),
            target_population: TargetPopulation::AllObserved,
            max_paths: 64,
            max_len: 16,
        }
    }

    /// Restrict to paths that visit these intermediate nodes (in any order).
    #[must_use]
    pub fn with_path_nodes(mut self, nodes: impl Into<Arc<[VariableId]>>) -> Self {
        self.path_nodes = nodes.into();
        self
    }

    /// Cap path enumeration.
    #[must_use]
    pub const fn with_max_paths(mut self, max_paths: usize) -> Self {
        self.max_paths = max_paths;
        self
    }

    /// Cap path length.
    #[must_use]
    pub const fn with_max_len(mut self, max_len: usize) -> Self {
        self.max_len = max_len;
        self
    }

    /// Set target population.
    #[must_use]
    pub fn with_target_population(mut self, population: TargetPopulation) -> Self {
        self.target_population = population;
        self
    }

    /// Validate ids, interventions, and limits.
    ///
    /// # Errors
    ///
    /// Treatment equals outcome, zero limits, path-node overlaps, or bad interventions.
    pub fn validate(&self) -> Result<(), QueryError> {
        if self.treatment == self.outcome {
            return Err(QueryError::TreatmentEqualsOutcome { id: self.treatment });
        }
        if self.max_paths == 0 {
            return Err(QueryError::NonPositivePathLimit);
        }
        if self.max_len == 0 {
            return Err(QueryError::NonPositivePathLimit);
        }
        if self.path_nodes.iter().any(|&n| n == self.treatment || n == self.outcome) {
            return Err(QueryError::PathNodeOverlapsTreatmentOrOutcome);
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
        self.target_population.validate()?;
        Ok(())
    }
}

#[cfg(test)]
mod sequence_target_regressions {
    use super::*;
    use crate::intervention::{InterventionSequence, SequencedIntervention, TemporalPolicy};

    #[test]
    fn distribution_checks_every_sequence_target() {
        let v = VariableId::from_raw;
        let sequence = Intervention::sequence(InterventionSequence::new(vec![
            SequencedIntervention::new(
                Intervention::set(v(0), Value::f64(1.0)),
                TemporalPolicy::pulse(0),
            ),
            SequencedIntervention::new(
                Intervention::set(v(1), Value::f64(2.0)),
                TemporalPolicy::pulse(1),
            ),
        ]));
        assert!(matches!(
            InterventionalDistributionQuery::new(v(1), [sequence.clone()]).validate(),
            Err(QueryError::OutcomeIsInterventionTarget { .. })
        ));
        assert!(matches!(
            InterventionalDistributionQuery::new(v(2), [sequence.clone()])
                .with_conditioning([v(1)])
                .validate(),
            Err(QueryError::ConditioningOverlapsOutcomeOrIntervention)
        ));
        assert!(
            InterventionalDistributionQuery::new(v(2), [sequence.clone()])
                .with_conditioning([v(3)])
                .validate()
                .is_ok()
        );
        let nested =
            Intervention::sequence(InterventionSequence::new(vec![SequencedIntervention::new(
                sequence,
                TemporalPolicy::pulse(2),
            )]));
        for intervention in [nested, Intervention::set(v(1), Value::f64(1.0))] {
            assert!(matches!(InterventionalDistributionQuery::new(v(2), [intervention.clone()])
                .with_outcomes([v(2), v(1)]).validate(),
                Err(QueryError::OutcomeIsInterventionTarget { id }) if id == v(1)));
            assert!(matches!(
                InterventionalDistributionQuery::new(v(2), [intervention])
                    .with_conditioning([v(1)])
                    .validate(),
                Err(QueryError::ConditioningOverlapsOutcomeOrIntervention)
            ));
        }
    }
}
