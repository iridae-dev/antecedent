//! The adaptive-procedure matrix: every combination of assignment policy,
//! outcome structure, monitoring strategy and stopping rule, and what the
//! engine does with it.
//!
//! Each cell is exactly one of:
//!
//! * [`CellStatus::Supported`]: a design contract, an estimator and an
//!   uncertainty method exist for the cell, per inferential paradigm listed.
//!   A supported cell still reports point values only: the interval and
//!   guarantee routes is not supported.
//! * [`CellStatus::Closed`]: refused with a typed reason. Either the cell is
//!   not a coherent procedure, or it pairs components that are each delivered
//!   but whose pairing is not: a guarantee for two components does not support
//!   their pairing.
//! * [`CellStatus::NotDelivered`]: coherent, not delivered, and owned.
//!
//! The matrix is a total function of the four axes; [`procedure_cells`]
//! enumerates the whole product so a cell cannot be left unlisted. No cell is
//! listed by hand: a cell is supported when an analyzer declares it handles it
//! ([`super::ADAPTIVE_ANALYZERS`]), with the paradigms those analyzers report, and
//! every refusal is a [`ProcedureRefusal`] whose text is registered in
//! `contract/reason_details.toml`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::analyzers::ADAPTIVE_ANALYZERS;

macro_rules! axis_enum {
    (
        $(#[$meta:meta])*
        $name:ident { $( $(#[$vmeta:meta])* $variant:ident => $text:literal ),+ $(,)? }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
        #[non_exhaustive]
        pub enum $name {
            $( $(#[$vmeta])* $variant, )+
        }

        impl $name {
            /// Every variant, in declaration order.
            pub const ALL: &'static [Self] = &[ $( Self::$variant, )+ ];

            /// Stable `snake_case` name.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $( Self::$variant => $text, )+
                }
            }

            /// Parse a wire name.
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|value| value.as_str() == name)
            }
        }
    };
}

axis_enum! {
    /// How arms are assigned to arriving units.
    AssignmentFamily {
        /// Probabilities fixed in advance and constant over units.
        FixedRandomization => "fixed_randomization",
        /// Beta-Bernoulli Thompson sampling: arm probabilities are the
        /// posterior probabilities that each arm is best.
        ThompsonBetaBernoulli => "thompson_beta_bernoulli",
        /// Epsilon-greedy over running arm means.
        EpsilonGreedy => "epsilon_greedy",
        /// Upper-confidence-bound assignment.
        UpperConfidenceBound => "upper_confidence_bound",
        /// Assignment that depends on unit covariates.
        ContextualBandit => "contextual_bandit",
        /// Assignment probabilities updated between batches.
        BatchedAdaptive => "batched_adaptive",
    }
}

axis_enum! {
    /// Structure of the outcomes collected per unit.
    OutcomeStructure {
        /// One outcome per unit.
        SingleOutcome => "single_outcome",
        /// Repeated measurements of each assigned unit.
        RepeatedMeasures => "repeated_measures",
        /// Units nested in clusters, assigned by cluster.
        HierarchicalClustered => "hierarchical_clustered",
        /// One choice among a declared set of options per unit, pooled over units. There is
        /// no assignment among arms: every unit faces the same declared choice set.
        CategoricalChoice => "categorical_choice",
        /// Repeated choices among a declared set of options by each respondent, with
        /// respondent-level heterogeneity in the choice shares.
        RepeatedChoice => "repeated_choice",
    }
}

axis_enum! {
    /// When the accumulating data are looked at.
    MonitoringStrategy {
        /// One analysis at the end.
        FinalAnalysisOnly => "final_analysis_only",
        /// A fixed number of interim looks.
        FixedInterimLooks => "fixed_interim_looks",
        /// Pre-specified looks with an alpha-spending function.
        GroupSequential => "group_sequential",
        /// A look after every observation.
        ContinuousMonitoring => "continuous_monitoring",
    }
}

axis_enum! {
    /// What a look can decide.
    StoppingRuleKind {
        /// Nothing: the planned horizon is run.
        NoStopping => "no_stopping",
        /// Stop for efficacy.
        Efficacy => "efficacy",
        /// Stop for futility.
        Futility => "futility",
        /// Stop for exhaustion of a resource.
        Resource => "resource",
        /// Stop when the expected loss of deciding falls below a threshold.
        DecisionTheoretic => "decision_theoretic",
    }
}

axis_enum! {
    /// Which inferential paradigm a result belongs to.
    InferenceParadigm {
        /// Posterior of a declared prior and likelihood.
        BayesianPosterior => "bayesian_posterior",
        /// A stopping decision from posterior expected loss.
        DecisionTheoreticStopping => "decision_theoretic_stopping",
        /// Inference as if the sample size and design were fixed in advance.
        FrequentistFixedSample => "frequentist_fixed_sample",
        /// Asymptotic frequentist inference from adaptively weighted scores.
        FrequentistAdaptiveWeighting => "frequentist_adaptive_weighting",
        /// Frequentist error control over pre-specified looks.
        FrequentistGroupSequential => "frequentist_group_sequential",
        /// Time-uniform frequentist inference from a confidence sequence.
        AnytimeValidFrequentist => "anytime_valid_frequentist",
    }
}

impl InferenceParadigm {
    /// What kind of statement the paradigm makes.
    #[must_use]
    pub const fn statement(self) -> &'static str {
        match self {
            Self::BayesianPosterior => {
                "a posterior under the declared prior, valid under any assignment rule that depends only on the observed history"
            }
            Self::DecisionTheoreticStopping => {
                "a stop-or-continue decision from posterior expected loss under a declared loss"
            }
            Self::FrequentistFixedSample => {
                "a sampling distribution that presumes a design fixed in advance"
            }
            Self::FrequentistAdaptiveWeighting => {
                "an adaptively weighted point estimate whose martingale variance estimate is uncalibrated"
            }
            Self::FrequentistGroupSequential => {
                "efficacy boundaries that spend a declared alpha over pre-specified looks"
            }
            Self::AnytimeValidFrequentist => {
                "a time-uniform confidence sequence for a bounded arm mean, uncalibrated as a whole procedure"
            }
        }
    }
}

/// One cell of the procedure matrix.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct ProcedureCell {
    /// How arms are assigned.
    pub assignment: AssignmentFamily,
    /// Structure of the outcomes.
    pub outcome: OutcomeStructure,
    /// When the data are looked at.
    pub monitoring: MonitoringStrategy,
    /// What a look can decide.
    pub stopping: StoppingRuleKind,
}

impl ProcedureCell {
    /// Stable identifier: the four axis names joined by `/`.
    #[must_use]
    pub fn identifier(&self) -> String {
        format!(
            "{}/{}/{}/{}",
            self.assignment.as_str(),
            self.outcome.as_str(),
            self.monitoring.as_str(),
            self.stopping.as_str()
        )
    }

    /// Whether data from this cell were collected under a design that
    /// adapts to outcomes or stops on them.
    #[must_use]
    pub const fn is_adaptive(&self) -> bool {
        !matches!(self.assignment, AssignmentFamily::FixedRandomization)
            || !matches!(self.monitoring, MonitoringStrategy::FinalAnalysisOnly)
            || !matches!(self.stopping, StoppingRuleKind::NoStopping)
    }
}

/// What the engine does with a cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CellStatus {
    /// An estimator and uncertainty method exist for these paradigms.
    Supported {
        /// Paradigms with a route for this cell.
        paradigms: &'static [InferenceParadigm],
    },
    /// Refused: the cell is not a coherent procedure.
    Incoherent {
        /// Why, and what would make it coherent.
        reason: &'static str,
    },
    /// Refused: every component is delivered but the pairing is not.
    PairingNotSupported {
        /// Why, and what would support it.
        reason: &'static str,
    },
    /// Coherent but not delivered; the owner is the named work item.
    NotDelivered {
        /// Owning work item.
        owner: &'static str,
        /// What is missing.
        reason: &'static str,
    },
}

impl CellStatus {
    /// Stable `snake_case` class name.
    #[must_use]
    pub const fn class(&self) -> &'static str {
        match self {
            Self::Supported { .. } => "supported",
            Self::Incoherent { .. } => "incoherent",
            Self::PairingNotSupported { .. } => "pairing_not_supported",
            Self::NotDelivered { .. } => "not_delivered",
        }
    }
}

// The text of every `adaptive_procedure` refusal detail (`contract/reason_details.toml`):
// `ADAPTIVE_PROCEDURE_REFUSALS`, generated by `scripts/generate_reason_details.py`.
include!("../../data/adaptive_procedure_refusals.rs");

/// One axis value of a procedure cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum ProcedureComponent {
    /// An assignment family.
    Assignment(AssignmentFamily),
    /// An outcome structure.
    Outcome(OutcomeStructure),
    /// A monitoring strategy.
    Monitoring(MonitoringStrategy),
    /// A stopping-rule kind.
    Stopping(StoppingRuleKind),
}

impl ProcedureComponent {
    /// The components of `cell`, in axis order.
    #[must_use]
    pub const fn of(cell: &ProcedureCell) -> [Self; 4] {
        [
            Self::Assignment(cell.assignment),
            Self::Outcome(cell.outcome),
            Self::Monitoring(cell.monitoring),
            Self::Stopping(cell.stopping),
        ]
    }

    /// Whether some analyzer handles a cell with this component.
    #[must_use]
    pub fn is_delivered(self) -> bool {
        ADAPTIVE_ANALYZERS.iter().any(|analyzer| match self {
            Self::Assignment(value) => analyzer.assignments.contains(&value),
            Self::Outcome(value) => analyzer.outcomes.contains(&value),
            Self::Monitoring(value) => analyzer.looks.iter().any(|(m, _)| *m == value),
            Self::Stopping(value) => analyzer.looks.iter().any(|(_, s)| *s == value),
        })
    }
}

/// Why a procedure cell is refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum ProcedureRefusal {
    /// A stopping rule with no interim analyses to act on.
    StoppingRuleWithoutLooks,
    /// Interim analyses with no stopping rule.
    LooksWithoutStoppingRule,
    /// A decision-theoretic rule under alpha spending.
    DecisionRuleUnderAlphaSpending,
    /// An adaptive assignment policy on a choice outcome.
    AdaptiveAssignmentOnChoice,
    /// No analyzer handles this component in any cell.
    NotDelivered(ProcedureComponent),
    /// Every component is handled by some analyzer but none handles the pairing.
    PairingNotSupported,
}

impl ProcedureRefusal {
    /// The stable detail id (`adaptive_procedure.<name>` in `contract/reason_details.toml`).
    ///
    /// # Panics
    /// For a component that is delivered, which is never refused as undelivered.
    #[must_use]
    pub const fn detail(self) -> &'static str {
        use AssignmentFamily as A;
        use MonitoringStrategy as M;
        use OutcomeStructure as O;
        use ProcedureComponent as C;
        use StoppingRuleKind as S;
        use antecedent_core::reason_details::adaptive_procedure as detail;
        match self {
            Self::StoppingRuleWithoutLooks => detail::STOPPING_RULE_WITHOUT_LOOKS,
            Self::LooksWithoutStoppingRule => detail::LOOKS_WITHOUT_STOPPING_RULE,
            Self::DecisionRuleUnderAlphaSpending => detail::DECISION_RULE_UNDER_ALPHA_SPENDING,
            Self::AdaptiveAssignmentOnChoice => detail::ADAPTIVE_ASSIGNMENT_ON_CHOICE,
            Self::PairingNotSupported => detail::PAIRING_NOT_SUPPORTED,
            Self::NotDelivered(component) => match component {
                C::Assignment(A::UpperConfidenceBound) => detail::UPPER_CONFIDENCE_BOUND,
                C::Assignment(A::ContextualBandit) => detail::CONTEXTUAL_ASSIGNMENT,
                C::Assignment(A::BatchedAdaptive) => detail::BATCHED_ASSIGNMENT,
                C::Outcome(O::HierarchicalClustered) => detail::HIERARCHICAL_OUTCOME,
                C::Monitoring(M::ContinuousMonitoring) => detail::CONTINUOUS_MONITORING,
                C::Stopping(S::Futility) => detail::FUTILITY_BOUNDARIES,
                C::Stopping(S::Resource) => detail::RESOURCE_STOPPING,
                _ => panic!("a delivered component has no not-delivered detail"),
            },
        }
    }

    /// The refusal's text, from `contract/reason_details.toml`.
    #[must_use]
    pub fn text(self) -> &'static str {
        let detail = self.detail();
        ADAPTIVE_PROCEDURE_REFUSALS
            .iter()
            .find(|(id, _)| *id == detail)
            .map_or(detail, |(_, text)| text)
    }

    /// The owning work item of an undelivered component: `adaptive_inference/<name>`.
    #[must_use]
    pub fn owner(self) -> Option<&'static str> {
        let Self::NotDelivered(_) = self else { return None };
        let detail = self.detail();
        ADAPTIVE_PROCEDURE_OWNERS.iter().find(|(id, _)| *id == detail).map(|(_, owner)| *owner)
    }

    /// The matrix status this refusal gives a cell.
    #[must_use]
    pub fn status(self) -> CellStatus {
        match self {
            Self::StoppingRuleWithoutLooks
            | Self::LooksWithoutStoppingRule
            | Self::DecisionRuleUnderAlphaSpending
            | Self::AdaptiveAssignmentOnChoice => CellStatus::Incoherent { reason: self.text() },
            Self::NotDelivered(_) => {
                CellStatus::NotDelivered { owner: self.owner().unwrap_or(""), reason: self.text() }
            }
            Self::PairingNotSupported => CellStatus::PairingNotSupported { reason: self.text() },
        }
    }
}

/// Why `cell` is refused, or `None` when an analyzer handles it.
///
/// Coherence first; then whether an analyzer handles the cell; then the first component, in
/// axis order, that no analyzer handles; otherwise the pairing is not supported.
#[must_use]
pub fn procedure_refusal(cell: &ProcedureCell) -> Option<ProcedureRefusal> {
    use AssignmentFamily as A;
    use MonitoringStrategy as M;
    use OutcomeStructure as O;
    use StoppingRuleKind as S;

    if cell.monitoring == M::FinalAnalysisOnly && cell.stopping != S::NoStopping {
        return Some(ProcedureRefusal::StoppingRuleWithoutLooks);
    }
    if cell.monitoring != M::FinalAnalysisOnly && cell.stopping == S::NoStopping {
        return Some(ProcedureRefusal::LooksWithoutStoppingRule);
    }
    if cell.monitoring == M::GroupSequential && cell.stopping == S::DecisionTheoretic {
        return Some(ProcedureRefusal::DecisionRuleUnderAlphaSpending);
    }
    if matches!(cell.outcome, O::CategoricalChoice | O::RepeatedChoice)
        && cell.assignment != A::FixedRandomization
    {
        return Some(ProcedureRefusal::AdaptiveAssignmentOnChoice);
    }
    if ADAPTIVE_ANALYZERS.iter().any(|analyzer| analyzer.handles(cell)) {
        return None;
    }
    if let Some(component) =
        ProcedureComponent::of(cell).into_iter().find(|component| !component.is_delivered())
    {
        return Some(ProcedureRefusal::NotDelivered(component));
    }
    Some(ProcedureRefusal::PairingNotSupported)
}

/// Every subset of the paradigms, in [`InferenceParadigm::ALL`] order, indexed by bit mask.
static PARADIGM_SUBSETS: [([InferenceParadigm; 6], usize); 64] = paradigm_subsets();

const fn paradigm_subsets() -> [([InferenceParadigm; 6], usize); 64] {
    let all = InferenceParadigm::ALL;
    let mut out = [([InferenceParadigm::BayesianPosterior; 6], 0); 64];
    let mut mask = 0;
    while mask < 64 {
        let mut i = 0;
        while i < all.len() {
            if mask & (1 << i) != 0 {
                out[mask].0[out[mask].1] = all[i];
                out[mask].1 += 1;
            }
            i += 1;
        }
        mask += 1;
    }
    out
}

/// The paradigms the analyzers that handle `cell` report, in [`InferenceParadigm::ALL`] order.
fn paradigms_of(cell: ProcedureCell) -> &'static [InferenceParadigm] {
    let mut mask = 0usize;
    for analyzer in ADAPTIVE_ANALYZERS.iter().filter(|analyzer| analyzer.handles(&cell)) {
        for paradigm in analyzer.paradigms {
            let index = InferenceParadigm::ALL.iter().position(|p| p == paradigm).unwrap_or(0);
            mask |= 1 << index;
        }
    }
    let (set, len) = &PARADIGM_SUBSETS[mask];
    &set[..*len]
}

/// What the engine does with `cell`. Total over the product of the axes.
///
/// Derived from the analyzers' declarations ([`super::ADAPTIVE_ANALYZERS`]): a cell some analyzer
/// handles is supported for the paradigms those analyzers report; any other cell is refused with
/// its [`ProcedureRefusal`].
#[must_use]
pub fn procedure_status(cell: &ProcedureCell) -> CellStatus {
    procedure_refusal(cell).map_or_else(
        || CellStatus::Supported { paradigms: paradigms_of(*cell) },
        ProcedureRefusal::status,
    )
}

/// Every cell of the matrix, in a fixed order: assignment, then outcome, then
/// monitoring, then stopping.
#[must_use]
pub fn procedure_cells() -> Vec<ProcedureCell> {
    let mut cells = Vec::with_capacity(
        AssignmentFamily::ALL.len()
            * OutcomeStructure::ALL.len()
            * MonitoringStrategy::ALL.len()
            * StoppingRuleKind::ALL.len(),
    );
    for &assignment in AssignmentFamily::ALL {
        for &outcome in OutcomeStructure::ALL {
            for &monitoring in MonitoringStrategy::ALL {
                for &stopping in StoppingRuleKind::ALL {
                    cells.push(ProcedureCell { assignment, outcome, monitoring, stopping });
                }
            }
        }
    }
    cells
}

/// The cells with at least one supported paradigm, with those paradigms.
#[must_use]
pub fn supported_routes() -> Vec<(ProcedureCell, &'static [InferenceParadigm])> {
    procedure_cells()
        .into_iter()
        .filter_map(|cell| match procedure_status(&cell) {
            CellStatus::Supported { paradigms } => Some((cell, paradigms)),
            _ => None,
        })
        .collect()
}
