//! What each adaptive analyzer handles.
//!
//! An analyzer is one estimator with its uncertainty method, under one design contract. Each
//! declares the inferential paradigms it reports and the procedure cells it handles: the
//! assignment families, the outcome structures and the (monitoring, stopping) pairs its design
//! contract is written for. The procedure matrix ([`super::procedure_status`]) is derived from
//! these declarations, and the analyzers read their own declaration when they run, so the matrix
//! cannot claim a cell its analyzer does not handle.
//!
//! The declarations live here, beside the cell axes, because the bind gate in this crate reads
//! them and the crates that implement the analyzers depend on this one. Each declaration names
//! the function that implements it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::matrix::{
    AssignmentFamily as A, InferenceParadigm as P, MonitoringStrategy as M, OutcomeStructure as O,
    ProcedureCell, StoppingRuleKind as S,
};

/// An analyzer's declaration: the paradigms it reports and the cells it handles.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct AdaptiveAnalyzer {
    /// Stable `snake_case` name.
    pub name: &'static str,
    /// The paradigms the analyzer reports for every cell it handles.
    pub paradigms: &'static [P],
    /// The assignment families its design contract is written for.
    pub assignments: &'static [A],
    /// The outcome structures it handles.
    pub outcomes: &'static [O],
    /// The (monitoring, stopping) pairs it handles.
    pub looks: &'static [(M, S)],
}

impl AdaptiveAnalyzer {
    /// Whether the analyzer handles `cell`.
    #[must_use]
    pub fn handles(&self, cell: &ProcedureCell) -> bool {
        self.assignments.contains(&cell.assignment)
            && self.outcomes.contains(&cell.outcome)
            && self.looks.contains(&(cell.monitoring, cell.stopping))
    }

    /// Whether the analyzer handles `cell` and reports `paradigm` for it.
    #[must_use]
    pub fn serves(&self, cell: &ProcedureCell, paradigm: P) -> bool {
        self.paradigms.contains(&paradigm) && self.handles(cell)
    }
}

/// Beta-Bernoulli conjugate posteriors of every arm, one binary outcome per unit, read at fixed
/// looks of a Thompson-sampled experiment (`antecedent_estimate::adaptive_inference::bayesian_posterior`).
pub const BETA_BERNOULLI_POSTERIOR: AdaptiveAnalyzer = AdaptiveAnalyzer {
    name: "beta_bernoulli_posterior",
    paradigms: &[P::BayesianPosterior],
    assignments: &[A::ThompsonBetaBernoulli],
    outcomes: &[O::SingleOutcome],
    looks: &[(M::FixedInterimLooks, S::Efficacy), (M::FixedInterimLooks, S::DecisionTheoretic)],
};

/// The expected-loss stopping decision on that posterior
/// (`antecedent_estimate::adaptive_inference::expected_loss_stopping`).
pub const POSTERIOR_EXPECTED_LOSS_STOPPING: AdaptiveAnalyzer = AdaptiveAnalyzer {
    name: "posterior_expected_loss_stopping",
    paradigms: &[P::DecisionTheoreticStopping],
    assignments: &[A::ThompsonBetaBernoulli],
    outcomes: &[O::SingleOutcome],
    looks: &[(M::FixedInterimLooks, S::DecisionTheoretic)],
};

/// The adaptively weighted augmented inverse-probability estimate of an epsilon-greedy
/// experiment read at fixed looks (`antecedent_estimate::adaptive_inference::adaptively_weighted_estimate`).
pub const ADAPTIVE_WEIGHTING: AdaptiveAnalyzer = AdaptiveAnalyzer {
    name: "adaptive_weighting",
    paradigms: &[P::FrequentistAdaptiveWeighting],
    assignments: &[A::EpsilonGreedy],
    outcomes: &[O::SingleOutcome],
    looks: &[(M::FixedInterimLooks, S::Efficacy)],
};

/// The same estimate over subjects with repeated measurements, weighted by subject and read once
/// at the end (`antecedent_estimate::adaptive_inference::adaptively_weighted_estimate` with a
/// size multiplier).
pub const REPEATED_MEASURES_WEIGHTING: AdaptiveAnalyzer = AdaptiveAnalyzer {
    name: "repeated_measures_weighting",
    paradigms: &[P::FrequentistAdaptiveWeighting],
    assignments: &[A::EpsilonGreedy],
    outcomes: &[O::RepeatedMeasures],
    looks: &[(M::FinalAnalysisOnly, S::NoStopping)],
};

/// Time-uniform confidence sequences for bounded arm means at fixed efficacy looks
/// (`antecedent_estimate::adaptive_inference::anytime_valid_arm_sequences`).
pub const ARM_CONFIDENCE_SEQUENCE: AdaptiveAnalyzer = AdaptiveAnalyzer {
    name: "arm_confidence_sequence",
    paradigms: &[P::AnytimeValidFrequentist],
    assignments: &[A::ThompsonBetaBernoulli, A::EpsilonGreedy],
    outcomes: &[O::SingleOutcome],
    looks: &[(M::FixedInterimLooks, S::Efficacy)],
};

/// Alpha-spending efficacy boundaries over pre-specified looks of a fixed randomization
/// (`antecedent_estimate::adaptive_inference::group_sequential_decision`).
pub const GROUP_SEQUENTIAL: AdaptiveAnalyzer = AdaptiveAnalyzer {
    name: "group_sequential",
    paradigms: &[P::FrequentistGroupSequential],
    assignments: &[A::FixedRandomization],
    outcomes: &[O::SingleOutcome],
    looks: &[(M::GroupSequential, S::Efficacy)],
};

/// Fixed-sample inference of a design fixed in advance, read once at the end
/// (`antecedent::analysis::adaptive_inference::AdaptiveInferenceSession::fixed_sample`).
pub const FIXED_SAMPLE: AdaptiveAnalyzer = AdaptiveAnalyzer {
    name: "fixed_sample",
    paradigms: &[P::FrequentistFixedSample],
    assignments: &[A::FixedRandomization],
    outcomes: &[O::SingleOutcome],
    looks: &[(M::FinalAnalysisOnly, S::NoStopping)],
};

/// The participant-level procedure: a beta-binomial count per participant, Thompson allocation
/// with a minimum exploration probability and decisions at completed-participant batch
/// boundaries (expected loss, futility and a recruitment cap), with a posterior claim and an
/// anytime-valid claim read at every look
/// (`antecedent::analysis::adaptive_participant_procedure`).
pub const PARTICIPANT_PROCEDURE: AdaptiveAnalyzer = AdaptiveAnalyzer {
    name: "participant_procedure",
    paradigms: &[P::BayesianPosterior, P::DecisionTheoreticStopping, P::AnytimeValidFrequentist],
    assignments: &[A::ThompsonBetaBernoulli],
    outcomes: &[O::RepeatedMeasures],
    looks: &[(M::FixedInterimLooks, S::DecisionTheoretic)],
};

/// The pooled Dirichlet posterior over the option shares of a categorical choice, read once at
/// the end, against a posterior-probability-best rule or against an expected-loss rule at fixed
/// looks (`antecedent_estimate::choice_inference`).
pub const CHOICE_POSTERIOR: AdaptiveAnalyzer = AdaptiveAnalyzer {
    name: "choice_posterior",
    paradigms: &[P::BayesianPosterior],
    assignments: &[A::FixedRandomization],
    outcomes: &[O::CategoricalChoice],
    looks: &[
        (M::FinalAnalysisOnly, S::NoStopping),
        (M::FixedInterimLooks, S::Efficacy),
        (M::FixedInterimLooks, S::DecisionTheoretic),
    ],
};

/// The expected-loss rule on the Dirichlet choice posterior at fixed looks
/// (`antecedent_estimate::choice_inference`).
pub const CHOICE_STOPPING: AdaptiveAnalyzer = AdaptiveAnalyzer {
    name: "choice_stopping",
    paradigms: &[P::DecisionTheoreticStopping],
    assignments: &[A::FixedRandomization],
    outcomes: &[O::CategoricalChoice],
    looks: &[(M::FixedInterimLooks, S::DecisionTheoretic)],
};

/// The hierarchical posterior of repeated choices: respondent-level heterogeneity, a posterior
/// over the population shares and the heterogeneity, read once or at expected-loss looks
/// (`antecedent::analysis::choice_inference`, hierarchical route).
pub const HIERARCHICAL_CHOICE_POSTERIOR: AdaptiveAnalyzer = AdaptiveAnalyzer {
    name: "hierarchical_choice_posterior",
    paradigms: &[P::BayesianPosterior],
    assignments: &[A::FixedRandomization],
    outcomes: &[O::RepeatedChoice],
    looks: &[(M::FinalAnalysisOnly, S::NoStopping), (M::FixedInterimLooks, S::DecisionTheoretic)],
};

/// The expected-loss rule on the hierarchical choice posterior at fixed looks
/// (`antecedent::analysis::choice_inference`, hierarchical route).
pub const HIERARCHICAL_CHOICE_STOPPING: AdaptiveAnalyzer = AdaptiveAnalyzer {
    name: "hierarchical_choice_stopping",
    paradigms: &[P::DecisionTheoreticStopping],
    assignments: &[A::FixedRandomization],
    outcomes: &[O::RepeatedChoice],
    looks: &[(M::FixedInterimLooks, S::DecisionTheoretic)],
};

/// Every analyzer.
pub const ADAPTIVE_ANALYZERS: &[AdaptiveAnalyzer] = &[
    BETA_BERNOULLI_POSTERIOR,
    POSTERIOR_EXPECTED_LOSS_STOPPING,
    ADAPTIVE_WEIGHTING,
    REPEATED_MEASURES_WEIGHTING,
    ARM_CONFIDENCE_SEQUENCE,
    GROUP_SEQUENTIAL,
    FIXED_SAMPLE,
    PARTICIPANT_PROCEDURE,
    CHOICE_POSTERIOR,
    CHOICE_STOPPING,
    HIERARCHICAL_CHOICE_POSTERIOR,
    HIERARCHICAL_CHOICE_STOPPING,
];
