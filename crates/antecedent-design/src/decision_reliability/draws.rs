//! The decision-draws carrier: per-draw utilities of a finite candidate set, the stream
//! each candidate's draws came from, and the declarations the reliability claims rest on.
//!
//! The carrier is estimator-free. Producers that will feed it: the cohort-decision route
//! (fitted effect model to cohort-mean decision) supplies per-draw cohort utilities with
//! `producer = "cohort_decision"`; the sequential-evaluation route supplies per-draw
//! policy values with `producer = "sequential_evaluation"`; a design-ranking or
//! decision-evaluation run that kept its simulated utilities may supply them with its
//! own producer label. Each producer declares the dependence; nothing is inferred.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_contract::{
    ExternalRefusal, InputAlignment, InputRole, PropagationDependence, PropagationInput,
    PropagationOperation, PropagationRequest, RequestedReading, check_propagation,
};
use antecedent_core::{CanonicalWriter, is_blank};
use serde::{Deserialize, Serialize};

use super::stream::{DrawSegment, StreamId};
use super::{MIN_DRAWS, ReliabilityError};

/// What law the draws are realizations of, and so which paradigm a ranking statement
/// carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceParadigm {
    /// Posterior or posterior-predictive draws: statements are posterior probabilities
    /// under the supplied posterior.
    Posterior,
    /// Replicates of a repeated-sampling simulation: statements are sampling
    /// frequencies under the simulated design.
    SamplingDistribution,
    /// The law is known exactly and the draws are Monte Carlo noise only: there is no
    /// source uncertainty to report.
    KnownLaw,
}

impl SourceParadigm {
    /// Stable lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Posterior => "posterior",
            Self::SamplingDistribution => "sampling_distribution",
            Self::KnownLaw => "known_law",
        }
    }
}

/// How the candidates' draws depend on each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateCoupling {
    /// Draw `i` of every candidate is the same simulated state (common random numbers
    /// or one posterior sample). Candidates are paired by draw index.
    SharedSimulation,
    /// The source law declares the candidates' utilities independent, and each
    /// candidate was drawn on its own stream; index pairing forms a product-law sample.
    DeclaredIndependent,
    /// Not declared. Refused wherever candidates are compared.
    Unknown,
}

impl CandidateCoupling {
    /// Stable lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SharedSimulation => "shared_simulation",
            Self::DeclaredIndependent => "declared_independent",
            Self::Unknown => "unknown",
        }
    }
}

/// Serial dependence of the draws within one candidate's stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WithinStreamDependence {
    /// Draws are serially independent.
    Independent,
    /// Draws form a dependent stream (Markov chain); standard errors use batch means.
    Autocorrelated,
    /// Not declared; every estimate refuses.
    Unknown,
}

impl WithinStreamDependence {
    /// Stable lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::Autocorrelated => "autocorrelated",
            Self::Unknown => "unknown",
        }
    }
}

/// How the finite candidate set came to exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateOrigin {
    /// The set was fixed before any utility was evaluated.
    Enumerated,
    /// The set was produced by a search that looked at evaluated utilities.
    AdaptivelyGenerated,
}

impl CandidateOrigin {
    /// Stable lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Enumerated => "enumerated",
            Self::AdaptivelyGenerated => "adaptively_generated",
        }
    }
}

/// The criterion by which one decision was chosen among the evaluated candidates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionRule {
    /// Largest expected utility.
    MaximizeExpectedUtility,
    /// Largest probability of exceeding a utility threshold.
    MaximizeThresholdProbability,
    /// Largest utility quantile.
    MaximizeQuantile,
    /// Largest lower-tail conditional value at risk.
    MaximizeCvar,
    /// Any other declared rule, by label.
    Declared(String),
}

impl SelectionRule {
    /// Stable label of the rule family (the calibration coordinate).
    #[must_use]
    pub fn kind(&self) -> String {
        match self {
            Self::MaximizeExpectedUtility => "maximize_expected_utility".into(),
            Self::MaximizeThresholdProbability => "maximize_threshold_probability".into(),
            Self::MaximizeQuantile => "maximize_quantile".into(),
            Self::MaximizeCvar => "maximize_cvar".into(),
            Self::Declared(label) => format!("declared:{label}"),
        }
    }
}

/// The identity of an adaptive candidate search: which generator produced the
/// candidates, under what budget, how many it evaluated, and how the decision was chosen.
///
/// Without it, a ranking or optimality statement over the retained candidates would
/// silently condition on a search the claim does not describe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateSearchRecord {
    /// Generator identity (algorithm, version and configuration label).
    pub generator: String,
    /// Most candidates the search was allowed to evaluate.
    pub budget: u64,
    /// Candidates the search actually evaluated, retained or not.
    pub n_evaluated: u64,
    /// The rule that chose the reported decision.
    pub selection_rule: SelectionRule,
    /// Stream the search itself drew from, when it was stochastic.
    pub generator_stream: Option<StreamId>,
}

impl CandidateSearchRecord {
    /// Typed length-delimited identity of the record.
    #[must_use]
    pub fn identity(&self) -> String {
        let mut writer = CanonicalWriter::new("decision_reliability.search_record.v1");
        writer
            .text(&self.generator)
            .word(self.budget)
            .word(self.n_evaluated)
            .text(&self.selection_rule.kind())
            .opt_text(self.generator_stream.as_ref().map(StreamId::digest_hex).as_deref());
        writer.finish_hex()
    }

    /// Whether the budget was fully used: the search stopped because it ran out, not
    /// because it converged, so the evaluated set is budget-limited.
    #[must_use]
    pub const fn budget_exhausted(&self) -> bool {
        self.n_evaluated >= self.budget
    }

    fn validate(&self, retained: usize) -> Result<(), ReliabilityError> {
        if is_blank(&self.generator) {
            return Err(ReliabilityError::SearchRecordInconsistent {
                message: "blank generator identity".into(),
            });
        }
        if self.n_evaluated < retained as u64 {
            return Err(ReliabilityError::SearchRecordInconsistent {
                message: format!(
                    "{} candidates retained but only {} evaluated",
                    retained, self.n_evaluated
                ),
            });
        }
        if self.budget == 0 || self.n_evaluated > self.budget {
            return Err(ReliabilityError::SearchRecordInconsistent {
                message: format!(
                    "{} evaluated against a budget of {}",
                    self.n_evaluated, self.budget
                ),
            });
        }
        Ok(())
    }
}

/// One candidate's per-draw utilities and the draws they were computed on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateDraws {
    /// Semantic candidate identity (never a position).
    pub id: String,
    /// Utility of this candidate at each draw.
    pub utilities: Vec<f64>,
    /// Stream segment the draws came from.
    pub segment: DrawSegment,
}

/// Utilities of a finite candidate set with stream identities and declared dependence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionDraws {
    /// Utility unit shared by every candidate.
    pub utility_unit: String,
    /// Producer label (`cohort_decision`, `sequential_evaluation`, or an external one).
    pub producer: String,
    /// Which law the draws realize.
    pub source: SourceParadigm,
    /// How the candidates' draws depend on each other.
    pub coupling: CandidateCoupling,
    /// Serial dependence within each stream.
    pub within_stream: WithinStreamDependence,
    /// Optional importance weights, one per draw index, shared by every candidate.
    pub weights: Option<Vec<f64>>,
    /// Earlier evaluations of these candidates on these same draws (each one looked at
    /// the draws). Declared by the producer; a stream already used this way is not a
    /// clean validation stream.
    pub repeated_evaluations: u64,
    /// How the candidate set came to exist.
    pub origin: CandidateOrigin,
    /// The search record, required when the set was adaptively generated.
    pub search_record: Option<CandidateSearchRecord>,
    /// The candidates.
    pub candidates: Vec<CandidateDraws>,
}

impl DecisionDraws {
    /// Number of candidates.
    #[must_use]
    pub fn n_candidates(&self) -> usize {
        self.candidates.len()
    }

    /// Number of draws per candidate (zero for an empty carrier).
    #[must_use]
    pub fn n_draws(&self) -> usize {
        self.candidates.first().map_or(0, |c| c.utilities.len())
    }

    /// Indices into [`Self::candidates`] in canonical (semantic id) order, so every
    /// result is invariant to the order the producer listed the candidates.
    #[must_use]
    pub fn canonical_order(&self) -> Vec<usize> {
        // Ids are unique in a valid carrier, so the id decides the order. A carrier that has not
        // been validated may repeat one; the full content then breaks the tie, so the digests
        // never depend on the order candidates were listed in. The index comes last and only
        // separates candidates whose whole content is equal.
        let keyed: Vec<_> = self
            .candidates
            .iter()
            .enumerate()
            .map(|(index, candidate)| {
                (
                    candidate.id.as_str(),
                    candidate.segment.digest_hex(),
                    candidate.utilities.iter().map(|u| u.to_bits()).collect::<Vec<_>>(),
                    index,
                )
            })
            .collect();
        antecedent_core::canonical_order::multiset(keyed)
            .into_iter()
            .map(|(_, _, _, index)| index)
            .collect()
    }

    /// The candidate with identity `id`.
    #[must_use]
    pub fn candidate(&self, id: &str) -> Option<&CandidateDraws> {
        self.candidates.iter().find(|c| c.id == id)
    }

    /// Number of candidates the search considered: the search record's count when one
    /// exists, otherwise the retained set.
    #[must_use]
    pub fn n_considered(&self) -> u64 {
        let retained = self.candidates.len() as u64;
        self.search_record.as_ref().map_or(retained, |r| r.n_evaluated.max(retained))
    }

    /// Digest of the candidate set identity: ids in canonical order, origin and the
    /// search record. Does not cover the draws.
    #[must_use]
    pub fn candidate_set_digest(&self) -> String {
        let mut writer = CanonicalWriter::new("decision_reliability.candidate_set.v1");
        writer.text(self.origin.as_str());
        let record = self.search_record.as_ref().map(CandidateSearchRecord::identity);
        writer.opt_text(record.as_deref());
        let ids: Vec<&str> =
            self.canonical_order().iter().map(|&i| self.candidates[i].id.as_str()).collect();
        writer.text_multiset(&ids);
        writer.finish_hex()
    }

    /// Digest of everything the carrier asserts: declarations, stream segments and
    /// every utility bit pattern, in canonical candidate order.
    #[must_use]
    pub fn digest_hex(&self) -> String {
        let mut writer = CanonicalWriter::new("decision_reliability.draws.v1");
        writer
            .text(&self.utility_unit)
            .text(&self.producer)
            .text(self.source.as_str())
            .text(self.coupling.as_str())
            .text(self.within_stream.as_str())
            .word(self.repeated_evaluations)
            .text(&self.candidate_set_digest());
        match &self.weights {
            Some(weights) => writer.word(1).reals(weights),
            None => writer.word(0),
        };
        // The candidate count is bound by the candidate-set digest above, so each candidate
        // follows without a count of its own.
        for i in antecedent_core::canonical_order::ordered(self.canonical_order()) {
            let candidate = &self.candidates[i];
            writer
                .text(&candidate.id)
                .text(&candidate.segment.digest_hex())
                .reals(&candidate.utilities);
        }
        writer.finish_hex()
    }

    /// Check shape, finiteness and every dependence declaration.
    ///
    /// # Errors
    /// Structural defects, undeclared dependence, a coupling that the stream
    /// identities contradict, or an adaptive set without its search record.
    pub fn validate(&self) -> Result<(), ReliabilityError> {
        let invalid = ReliabilityError::invalid;
        // The carrier is memory the caller already holds; the work done on it is admitted
        // against the execution context's budgets, not against a size cap here.
        if self.candidates.is_empty() {
            return Err(invalid("candidate_count", "at least one candidate is required"));
        }
        if is_blank(&self.utility_unit) || is_blank(&self.producer) {
            return Err(invalid("blank_label", "utility unit and producer must be named"));
        }
        let n = self.n_draws();
        let cells = n.checked_mul(self.candidates.len());
        if n < MIN_DRAWS || cells.is_none() {
            return Err(invalid("draw_count", "at least 4 draws, with a representable cell count"));
        }
        let mut ids = std::collections::BTreeSet::new();
        for candidate in &self.candidates {
            if is_blank(&candidate.id) || !ids.insert(candidate.id.as_str()) {
                return Err(invalid("candidate_id", "candidate ids must be non-blank and unique"));
            }
            if candidate.utilities.len() != n || candidate.segment.len != n as u64 {
                return Err(invalid("shape", "every candidate needs one utility per draw"));
            }
            if candidate.utilities.iter().any(|u| !u.is_finite()) {
                return Err(invalid("non_finite_utility", "utilities must be finite"));
            }
        }
        self.validate_weights(n)?;
        self.validate_dependence()?;
        self.validate_search()
    }

    fn validate_weights(&self, n: usize) -> Result<(), ReliabilityError> {
        let Some(weights) = &self.weights else {
            return Ok(());
        };
        if weights.len() != n || weights.iter().any(|w| !w.is_finite() || *w <= 0.0) {
            return Err(ReliabilityError::invalid(
                "weights",
                "weights must be finite and positive, one per draw",
            ));
        }
        if self.coupling == CandidateCoupling::DeclaredIndependent && self.candidates.len() > 1 {
            return Err(ReliabilityError::RouteNotSupported {
                message: "importance weights on independently drawn candidates have no shared \
                          state to weight"
                    .into(),
            });
        }
        if self.within_stream == WithinStreamDependence::Autocorrelated {
            return Err(ReliabilityError::RouteNotSupported {
                message: "importance weights on an autocorrelated stream: the variance of a \
                          weighted dependent stream is not estimated"
                    .into(),
            });
        }
        Ok(())
    }

    fn validate_dependence(&self) -> Result<(), ReliabilityError> {
        if self.within_stream == WithinStreamDependence::Unknown {
            return Err(ReliabilityError::DependenceUnknown { what: "within_stream_serial" });
        }
        if self.candidates.len() < 2 {
            return Ok(());
        }
        match self.coupling {
            CandidateCoupling::Unknown => {
                return Err(ReliabilityError::DependenceUnknown { what: "candidate_coupling" });
            }
            CandidateCoupling::SharedSimulation => {
                let first = &self.candidates[0].segment;
                if !self.candidates.iter().all(|c| c.segment.same_draws(first)) {
                    return Err(ReliabilityError::JointLawRequired {
                        reason: "shared_simulation_declared_but_segments_differ",
                    });
                }
            }
            CandidateCoupling::DeclaredIndependent => {
                let mut by_stream: BTreeMap<&StreamId, Vec<(u64, u64)>> = BTreeMap::new();
                for candidate in &self.candidates {
                    by_stream
                        .entry(&candidate.segment.stream)
                        .or_default()
                        .push((candidate.segment.start, candidate.segment.end()));
                }
                for ranges in by_stream.values_mut() {
                    ranges.sort_unstable();
                    if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
                        return Err(ReliabilityError::JointLawRequired {
                            reason: "declared_independent_but_draws_overlap",
                        });
                    }
                }
            }
        }
        // The stream identities are consistent with the declaration; whether the
        // candidates may be compared on that dependence is the propagation rule's call.
        self.support_comparison(PropagationOperation::Contrast).map(|_| ())
    }

    /// Whether candidates' draws may be paired by index for a rank, top-`k` or
    /// better-than statement. These are nonlinear functionals of the candidates'
    /// joint law, so the rule supports them only on an aligned joint law (one shared
    /// simulation): independently drawn candidates are refused, never paired by index.
    ///
    /// # Errors
    /// The propagation rule's refusal, as a [`ReliabilityError`].
    pub(crate) fn support_index_pairing(&self) -> Result<(), ReliabilityError> {
        if self.candidates.len() < 2 {
            return Ok(());
        }
        self.support_comparison(PropagationOperation::NonlinearFunctional).map(|_| ())
    }

    /// Run the propagation rule over the candidates as the inputs of `operation`.
    ///
    /// A shared simulation is one aligned joint law (the alignment identity is the
    /// shared segment's digest). A declared-independent set is independent marginals
    /// resting on distinct streams or disjoint ranges (the evidence identity of each
    /// candidate is its segment's digest).
    fn support_comparison(
        &self,
        operation: PropagationOperation,
    ) -> Result<antecedent_contract::PropagationPlan, ReliabilityError> {
        let (alignment, dependence) = match self.coupling {
            CandidateCoupling::SharedSimulation => (
                InputAlignment::Aligned { alignment_id: self.candidates[0].segment.digest_hex() },
                PropagationDependence::AlignedJointLaw,
            ),
            CandidateCoupling::DeclaredIndependent => {
                (InputAlignment::IndependentMarginals, PropagationDependence::DeclaredIndependent)
            }
            CandidateCoupling::Unknown => {
                return Err(ReliabilityError::DependenceUnknown { what: "candidate_coupling" });
            }
        };
        let request = PropagationRequest {
            operation,
            inputs: self
                .candidates
                .iter()
                .map(|candidate| PropagationInput {
                    id: candidate.id.clone(),
                    evidence_id: candidate.segment.digest_hex(),
                    role: InputRole::Estimate,
                    alignment: alignment.clone(),
                })
                .collect(),
            dependence,
            reading: RequestedReading::Point,
        };
        check_propagation(&request).map_err(|refusal| rule_refusal(&refusal))
    }

    fn validate_search(&self) -> Result<(), ReliabilityError> {
        match (&self.origin, &self.search_record) {
            (CandidateOrigin::AdaptivelyGenerated, None) => {
                Err(ReliabilityError::SearchRecordRequired { candidates: self.candidates.len() })
            }
            (_, Some(record)) => record.validate(self.candidates.len()),
            (CandidateOrigin::Enumerated, None) => Ok(()),
        }
    }
}

/// The propagation rule's refusal as the carrier's typed error: undeclared dependence
/// stays undeclared, and a pairing the rule does not support is a joint-law refusal.
fn rule_refusal(refusal: &ExternalRefusal) -> ReliabilityError {
    if refusal.code == antecedent_core::reason_code!("sampling_dependence_unknown") {
        return ReliabilityError::DependenceUnknown { what: "candidate_coupling" };
    }
    let reason = match refusal.detail.as_str() {
        antecedent_core::reason_details::joint_law_propagation::NONLINEAR_NEEDS_ALIGNED_JOINT_LAW => {
            "nonlinear_needs_aligned_joint_law"
        }
        antecedent_core::reason_details::joint_law_propagation::INDEX_PAIRING_REFUSED => "index_pairing_refused",
        antecedent_core::reason_details::joint_law_propagation::ALIGNMENT_MISMATCH => "alignment_mismatch",
        antecedent_core::reason_details::joint_law_propagation::SHARED_EVIDENCE_DECLARED_INDEPENDENT => {
            "shared_evidence_declared_independent"
        }
        _ => "propagation_rule_refused",
    };
    ReliabilityError::JointLawRequired { reason }
}

#[cfg(test)]
mod candidate_set_identity_review {
    use super::super::stream::StreamPurpose;
    use super::*;

    #[test]
    fn candidate_set_identity_matches_ids_origin_and_search_independently() {
        let segment =
            DrawSegment::whole(StreamId::new(1, StreamPurpose::Evaluation, 0, "shared"), 4);
        let mut cases = Vec::new();
        // Every nonempty subset of three distinct labels, both listing orders, two
        // origins, and two adaptive budgets. Utilities are intentionally changed
        // under reversal: this digest describes the set, not evaluated draws.
        for mask in 1u8..8 {
            for adaptive in [false, true] {
                for budget in if adaptive { vec![3u64, 4] } else { vec![0] } {
                    for reverse in [false, true] {
                        let mut ids: Vec<_> = ["a", "b", "c"]
                            .into_iter()
                            .enumerate()
                            .filter_map(|(i, id)| (mask & (1 << i) != 0).then_some(id))
                            .collect();
                        let key_ids = ids.clone();
                        if reverse {
                            ids.reverse();
                        }
                        let search_record = adaptive.then(|| CandidateSearchRecord {
                            generator: "search".into(),
                            budget,
                            n_evaluated: 3,
                            selection_rule: SelectionRule::MaximizeExpectedUtility,
                            generator_stream: None,
                        });
                        let value = DecisionDraws {
                            utility_unit: "utility".into(),
                            producer: "test".into(),
                            source: SourceParadigm::Posterior,
                            coupling: CandidateCoupling::SharedSimulation,
                            within_stream: WithinStreamDependence::Independent,
                            weights: None,
                            repeated_evaluations: 0,
                            origin: if adaptive {
                                CandidateOrigin::AdaptivelyGenerated
                            } else {
                                CandidateOrigin::Enumerated
                            },
                            search_record,
                            candidates: ids
                                .iter()
                                .map(|id| CandidateDraws {
                                    id: (*id).into(),
                                    utilities: vec![if reverse { 1.0 } else { 0.0 }; 4],
                                    segment: segment.clone(),
                                })
                                .collect(),
                        };
                        assert!(value.validate().is_ok());
                        cases.push(((key_ids, adaptive, budget), value.candidate_set_digest()));
                    }
                }
            }
        }
        for (left_key, left_digest) in &cases {
            for (right_key, right_digest) in &cases {
                assert_eq!(
                    left_key == right_key,
                    left_digest == right_digest,
                    "candidate set identity: {left_key:?} {right_key:?}"
                );
            }
        }
        let duplicate = DecisionDraws {
            utility_unit: "utility".into(),
            producer: "test".into(),
            source: SourceParadigm::Posterior,
            coupling: CandidateCoupling::SharedSimulation,
            within_stream: WithinStreamDependence::Independent,
            weights: None,
            repeated_evaluations: 0,
            origin: CandidateOrigin::Enumerated,
            search_record: None,
            candidates: vec![
                CandidateDraws {
                    id: "a".into(),
                    utilities: vec![0.0; 4],
                    segment: segment.clone(),
                },
                CandidateDraws { id: "a".into(), utilities: vec![1.0; 4], segment },
            ],
        };
        assert!(matches!(
            duplicate.validate(),
            Err(ReliabilityError::InvalidInput { slot: "candidate_id", .. })
        ));
    }
}
