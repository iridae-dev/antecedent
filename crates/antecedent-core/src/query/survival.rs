//! Randomized survival and competing-risk query contract.
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::fault::SurvivalFault;
use super::{ObservationAssumption, QueryError};
use crate::canonical_encode::{CanonicalEncode, encode_option, encode_variables, i64_bits};
use crate::identity::CanonicalWriter;
use crate::ids::VariableId;
use std::sync::Arc;

/// Caller-supplied censoring survival on a common time grid.
///
/// Each column contains the left-limit survival G(t-) = P(C >= t) at its
/// corresponding time for every observation, including subjects censored exactly
/// at t. The probabilities are treated as
/// known; this query does not fit or validate a censoring model.
#[derive(Clone, Debug, PartialEq)]
pub struct KnownCensoringSurvival {
    /// Common time grid beginning at zero and ending at the query horizon.
    pub times: Arc<[f64]>,
    /// Data columns holding each subject's left-limit G(t-) = P(C >= t).
    pub columns: Arc<[VariableId]>,
    /// Strict positivity floor applied to every supplied probability.
    pub minimum_probability: f64,
}

/// `columns` are aligned with `times` and keep their order.
impl CanonicalEncode for KnownCensoringSurvival {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.reals(&self.times);
        encode_variables(writer, &self.columns);
        writer.real(self.minimum_probability);
    }
}

/// Fit reverse product-limit censoring on the analysis subjects, refitting each subject draw.
///
/// Entry is independent of event, cause, censoring and the censoring stratum given the arm
/// and entry stratum. The declared source population is the randomized population before
/// entry, with fixed proportions for the two entry strata. Censoring is independent of the
/// latent event and cause given the arm and both baseline strata.
#[derive(Clone, Debug, PartialEq)]
pub struct StratifiedCensoringSurvival {
    /// Binary baseline stratum that determines the conditional entry law.
    pub entry_stratum: VariableId,
    /// Binary baseline stratum distinguishing censoring laws within each entry stratum.
    pub censoring_stratum: VariableId,
    /// Fixed probabilities of entry stratum zero and one in the pre-entry population.
    pub population_weights: [f64; 2],
    /// Minimum fitted censoring survival before each time through the horizon.
    pub minimum_probability: f64,
}

impl CanonicalEncode for StratifiedCensoringSurvival {
    fn encode(&self, writer: &mut CanonicalWriter) {
        self.entry_stratum.encode(writer);
        self.censoring_stratum.encode(writer);
        writer.reals(&self.population_weights).real(self.minimum_probability);
    }
}

/// Requested functional of a right-censored event-time distribution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SurvivalFunctional {
    /// Arm survival curves and restricted mean survival time through `tau`.
    SurvivalAndRmst,
    /// Arm cumulative-incidence curves for a positive event-cause code.
    CumulativeIncidence {
        /// Target event code; zero is reserved for censoring.
        target_cause: i64,
    },
}

impl CanonicalEncode for SurvivalFunctional {
    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::SurvivalAndRmst => {
                writer.word(1);
            }
            Self::CumulativeIncidence { target_cause } => {
                writer.word(2).word(i64_bits(*target_cause));
            }
        }
    }
}

/// A randomized two-arm event-time query with an explicit observation claim.
///
/// The event column is zero for censoring and one for a binary event, or a
/// positive cause code for competing risks. `IndependentGiven([])` declares
/// marginally independent censoring and, when present, entry. Conditional
/// censoring requires caller-supplied known censoring survival. Combining
/// known censoring survival with delayed entry retains the marginal empty-set
/// observation claim; conditional entry is not adjusted.
#[derive(Clone, Debug, PartialEq)]
pub struct SurvivalQuery {
    /// Observed follow-up duration.
    pub duration: VariableId,
    /// Event indicator or coded event cause.
    pub event: VariableId,
    /// Observed binary randomized treatment assignment.
    pub treatment: VariableId,
    /// Restriction horizon shared by both arms.
    pub tau: f64,
    /// Left-truncation entry time, when observed.
    pub delayed_entry: Option<VariableId>,
    /// Optional known conditional censoring survival, aligned by data row.
    pub known_censoring: Option<KnownCensoringSurvival>,
    /// Fit a named, arm/stratum reverse product-limit learner on retained subjects.
    pub stratified_censoring: Option<StratifiedCensoringSurvival>,
    /// Explicit independent-censoring and entry assumption.
    pub observation_assumption: ObservationAssumption,
    /// Requested curve or competing-risk functional.
    pub functional: SurvivalFunctional,
}

/// Every field is written.
impl CanonicalEncode for SurvivalQuery {
    fn encode(&self, writer: &mut CanonicalWriter) {
        self.duration.encode(writer);
        self.event.encode(writer);
        self.treatment.encode(writer);
        writer.real(self.tau);
        encode_option(writer, self.delayed_entry.as_ref());
        encode_option(writer, self.known_censoring.as_ref());
        self.observation_assumption.encode(writer);
        self.functional.encode(writer);
        if let Some(learner) = &self.stratified_censoring {
            writer.text("stratified_reverse_product_limit");
            learner.encode(writer);
        }
    }
}

impl SurvivalQuery {
    /// Validate identifiers, horizon, functional, and observation contract.
    ///
    /// # Errors
    ///
    /// Returns [`QueryError::InvalidSurvival`] when the duration, event,
    /// treatment, and entry columns are not distinct, the horizon `tau` is not
    /// finite and positive, a cumulative-incidence target cause is not a
    /// positive event code, delayed entry is combined with known censoring
    /// under a non-marginal observation assumption, or a supplied known
    /// censoring schedule is malformed or its probability columns overlap entry.
    pub fn validate(&self) -> Result<(), QueryError> {
        if self.duration == self.event
            || self.duration == self.treatment
            || self.event == self.treatment
            || self.delayed_entry.is_some_and(|entry| {
                entry == self.duration || entry == self.event || entry == self.treatment
            })
        {
            return Err(QueryError::InvalidSurvival(SurvivalFault::ColumnsNotDistinct));
        }
        if !self.tau.is_finite() || self.tau <= 0.0 {
            return Err(QueryError::InvalidSurvival(SurvivalFault::Horizon));
        }
        if matches!(self.functional, SurvivalFunctional::CumulativeIncidence { target_cause } if target_cause <= 0)
        {
            return Err(QueryError::InvalidSurvival(SurvivalFault::TargetCause));
        }
        if let Some(learner) = &self.stratified_censoring {
            let strata = [learner.entry_stratum, learner.censoring_stratum];
            let [p0, p1] = learner.population_weights;
            if self.known_censoring.is_some()
                || strata[0] == strata[1]
                || strata.iter().any(|id| {
                    [self.duration, self.event, self.treatment].contains(id)
                        || self.delayed_entry == Some(*id)
                })
                || !matches!(&self.observation_assumption,
                    ObservationAssumption::IndependentGiven(vars) if vars.as_ref() == strata)
                || !p0.is_finite()
                || !p1.is_finite()
                || p0 <= 0.0
                || p1 <= 0.0
                || (p0 + p1 - 1.0).abs() > 1e-12
                || !(learner.minimum_probability > 0.0 && learner.minimum_probability <= 1.0)
            {
                return Err(QueryError::InvalidSurvival(SurvivalFault::ConditionalObservation));
            }
            return Ok(());
        }
        if let Some(known) = &self.known_censoring {
            if self.delayed_entry.is_some()
                && !matches!(&self.observation_assumption, ObservationAssumption::IndependentGiven(vars) if vars.is_empty())
            {
                return Err(QueryError::InvalidSurvival(SurvivalFault::EntryWithKnownCensoring));
            }
            if known.times.len() < 2
                || known.columns.len() != known.times.len()
                || known.times[0] != 0.0
                || (known.times[known.times.len() - 1] - self.tau).abs() > 1e-10
                || known.times.iter().any(|time| !time.is_finite())
                || known.times.windows(2).any(|pair| pair[0] >= pair[1])
                || !known.minimum_probability.is_finite()
                || !(0.0..=1.0).contains(&known.minimum_probability)
                || known.minimum_probability == 0.0
                || known.columns.iter().any(|id| {
                    *id == self.duration
                        || *id == self.event
                        || *id == self.treatment
                        || self.delayed_entry == Some(*id)
                })
                || known
                    .columns
                    .iter()
                    .enumerate()
                    .any(|(index, id)| known.columns[..index].contains(id))
            {
                return Err(QueryError::InvalidSurvival(SurvivalFault::KnownCensoring));
            }
        }
        if !matches!(&self.observation_assumption, ObservationAssumption::IndependentGiven(vars) if self.known_censoring.is_some() || vars.is_empty())
        {
            return Err(QueryError::InvalidSurvival(SurvivalFault::RandomizedCensoring));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn query() -> SurvivalQuery {
        SurvivalQuery {
            duration: VariableId::from_raw(0),
            event: VariableId::from_raw(1),
            treatment: VariableId::from_raw(2),
            tau: 2.0,
            delayed_entry: None,
            stratified_censoring: None,
            known_censoring: None,
            observation_assumption: ObservationAssumption::IndependentGiven(Arc::from([])),
            functional: SurvivalFunctional::SurvivalAndRmst,
        }
    }

    #[test]
    fn observation_contract_requires_a_marginal_claim_with_entry_and_known_censoring() {
        let conditional =
            ObservationAssumption::IndependentGiven(Arc::from([VariableId::from_raw(3)]));
        let marginal = ObservationAssumption::IndependentGiven(Arc::from([]));
        let known = KnownCensoringSurvival {
            times: Arc::from([0.0, 1.0, 2.0]),
            columns: Arc::from([
                VariableId::from_raw(4),
                VariableId::from_raw(5),
                VariableId::from_raw(6),
            ]),
            minimum_probability: 0.01,
        };
        let build = |assumption: &ObservationAssumption, entry: bool, censoring: bool| {
            let mut q = query();
            q.observation_assumption = assumption.clone();
            q.delayed_entry = entry.then(|| VariableId::from_raw(7));
            q.known_censoring = censoring.then(|| known.clone());
            q
        };
        let cases = [
            ("marginal claim, no entry, no known censoring", build(&marginal, false, false), true),
            ("conditional censoring without adjustment", build(&conditional, false, false), false),
            ("conditional claim with known censoring", build(&conditional, false, true), true),
            (
                "conditional claim with entry and known censoring",
                build(&conditional, true, true),
                false,
            ),
            ("marginal claim with entry and known censoring", build(&marginal, true, true), true),
        ];
        for (case, q, accepted) in cases {
            assert_eq!(q.validate().is_ok(), accepted, "{case}");
        }
    }

    #[test]
    fn known_censoring_columns_cannot_alias_survival_input_columns() {
        let mut q = query();
        q.delayed_entry = Some(VariableId::from_raw(3));
        q.known_censoring = Some(KnownCensoringSurvival {
            times: Arc::from([0.0, 1.0, 2.0]),
            columns: Arc::from([
                VariableId::from_raw(4),
                VariableId::from_raw(5),
                VariableId::from_raw(6),
            ]),
            minimum_probability: 0.01,
        });
        assert!(q.validate().is_ok());
        for alias in [q.duration, q.event, q.treatment, q.delayed_entry.unwrap()] {
            q.known_censoring.as_mut().unwrap().columns =
                Arc::from([VariableId::from_raw(4), alias, VariableId::from_raw(6)]);
            assert!(matches!(
                q.validate(),
                Err(QueryError::InvalidSurvival(SurvivalFault::KnownCensoring))
            ));
        }
        q.known_censoring.as_mut().unwrap().columns =
            Arc::from([VariableId::from_raw(4), VariableId::from_raw(4), VariableId::from_raw(6)]);
        assert!(matches!(
            q.validate(),
            Err(QueryError::InvalidSurvival(SurvivalFault::KnownCensoring))
        ));
    }

    #[test]
    fn known_censoring_identity_keeps_time_column_associations() {
        let mut cases = Vec::new();
        for middle in [0.5_f64, 1.0] {
            for swapped in [false, true] {
                for floor in [0.01_f64, 0.1] {
                    let mut columns =
                        [VariableId::from_raw(4), VariableId::from_raw(5), VariableId::from_raw(6)];
                    if swapped {
                        columns.swap(1, 2);
                    }
                    let mut q = query();
                    q.known_censoring = Some(KnownCensoringSurvival {
                        times: Arc::from([0.0, middle, 2.0]),
                        columns: Arc::from(columns),
                        minimum_probability: floor,
                    });
                    assert!(q.validate().is_ok());
                    let mut writer = CanonicalWriter::new("survival.associations.test");
                    q.encode(&mut writer);
                    cases.push(((middle.to_bits(), swapped, floor.to_bits()), writer.finish()));
                }
            }
        }
        for (left_key, left_identity) in &cases {
            for (right_key, right_identity) in &cases {
                assert_eq!(
                    left_identity == right_identity,
                    left_key == right_key,
                    "censoring association: {left_key:?} {right_key:?}"
                );
            }
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
            let mut q = query();
            q.tau = bad;
            assert!(matches!(
                q.validate(),
                Err(QueryError::InvalidSurvival(SurvivalFault::Horizon))
            ));
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0, 1.1] {
            let mut q = query();
            q.known_censoring = Some(KnownCensoringSurvival {
                times: Arc::from([0.0, 2.0]),
                columns: Arc::from([VariableId::from_raw(4), VariableId::from_raw(5)]),
                minimum_probability: bad,
            });
            assert!(matches!(
                q.validate(),
                Err(QueryError::InvalidSurvival(SurvivalFault::KnownCensoring))
            ));
        }
    }
}
