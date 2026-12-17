//! Wire declarations and replay comparison for observation queries.

use antecedent_core::canonical_order;
use antecedent_model::observation_query::{AggregateConstraint, AggregateRow};
use antecedent_model::observation_uncertainty::{RedrawPrior, RedrawTarget};
use serde::{Deserialize, Serialize};

use crate::measurement_model_wire::MeasurementModelWire;
use crate::replay_tolerance::{ReplayNonFinite, ReplayScale, ReplayTolerance};

// ----------------------------------------------------------------- the wire

/// A recorded value of an indicator, with the measurement model that relates
/// the indicator to the construct it is offered for.
#[derive(Clone, Debug, Eq, PartialEq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredSlotWire {
    /// The model variable that is the construct.
    pub construct: String,
    /// Stable identity of the recorded column.
    pub indicator_id: String,
    /// Kind of the recorded column (a `MeasurementKind` name).
    pub indicator_kind: String,
    /// The recorded level, in the construct's level coding.
    pub recorded_level: String,
    /// For a binary indicator, the positive level of the construct.
    pub positive_level: Option<String>,
    /// Coordinate system of the recorded column.
    pub representation_system: String,
    /// Version of that coordinate system.
    pub representation_version: u32,
    /// The measurement model.
    pub model: MeasurementModelWire,
}

/// A complete conditional joint law of recorded indicators given one finite
/// construct. Probabilities are row-major `[construct level][indicator cell]`;
/// indicator cells use the listed domains in lexicographic product order.
/// This table permits dependent indicator errors without multiplying their
/// marginal confusion matrices.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DependentMeasurementWire {
    /// The latent construct named by the composed model.
    pub construct: String,
    /// Population where the joint measurement law applies.
    pub population_id: String,
    /// Regime where the joint measurement law applies.
    pub regime_id: String,
    /// Evidence or model identity supporting the declared table.
    pub evidence_id: String,
    /// Indicator identities in ascending order.
    pub indicator_ids: Vec<String>,
    /// Nonempty levels of each indicator, in table order.
    pub indicator_levels: Vec<Vec<String>>,
    /// Construct levels in the composed model's order.
    pub construct_levels: Vec<String>,
    /// Complete normalized conditional probabilities as IEEE bit patterns.
    pub probability_bits: Vec<u64>,
}

/// The data one mechanism's numbers were fitted from, retained for redraw.
#[derive(Clone, Debug, Eq, PartialEq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum RetainedMechanismWire {
    /// Sufficient statistics of a regression on the mechanism's declared
    /// parents, intercept first.
    Gaussian {
        /// The variable the mechanism produces.
        variable: String,
        /// The regressors after the intercept, in the order of the statistics.
        parents: Vec<String>,
        /// Row-major Gram matrix `X'X`, as bit patterns.
        gram_bits: Vec<u64>,
        /// `X'y`, as bit patterns.
        xty_bits: Vec<u64>,
        /// `y'y`, as bits.
        yty_bits: u64,
        /// Rows the statistics were computed from.
        rows: u64,
    },
    /// Counts of each parent configuration of a finite mechanism.
    Table {
        /// The variable the mechanism produces.
        variable: String,
        /// `(parent configuration, (level, count))`, one entry per configuration.
        #[allow(
            clippy::type_complexity,
            reason = "the public versioned wire keeps its parent-configuration and level/count tuple shape; a one-use alias would hide this artifact contract"
        )]
        rows: Vec<(Vec<(String, String)>, Vec<(String, u64)>)>,
    },
}

impl RetainedMechanismWire {
    fn variable(&self) -> &str {
        match self {
            Self::Gaussian { variable, .. } | Self::Table { variable, .. } => variable,
        }
    }
}

/// The priors of a redraw, as bit patterns.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RedrawPriorWire {
    /// Dirichlet concentration added to every cell count.
    pub dirichlet_alpha_bits: u64,
    /// Prior precision of every regression coefficient relative to the error variance.
    pub coefficient_precision_bits: u64,
    /// Inverse-Gamma shape of the error variance.
    pub variance_shape_bits: u64,
    /// Inverse-Gamma scale of the error variance.
    pub variance_scale_bits: u64,
}

impl From<&RedrawPrior> for RedrawPriorWire {
    fn from(prior: &RedrawPrior) -> Self {
        Self {
            dirichlet_alpha_bits: prior.dirichlet_alpha.to_bits(),
            coefficient_precision_bits: prior.coefficient_precision.to_bits(),
            variance_shape_bits: prior.variance_shape.to_bits(),
            variance_scale_bits: prior.variance_scale.to_bits(),
        }
    }
}

impl RedrawPriorWire {
    pub(super) fn to_prior(&self) -> RedrawPrior {
        RedrawPrior {
            dirichlet_alpha: f64::from_bits(self.dirichlet_alpha_bits),
            coefficient_precision: f64::from_bits(self.coefficient_precision_bits),
            variance_shape: f64::from_bits(self.variance_shape_bits),
            variance_scale: f64::from_bits(self.variance_scale_bits),
        }
    }
}

/// The conditional functional whose parameter uncertainty is redrawn.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum RedrawTargetWire {
    /// Conditional mean and variance of a continuous outcome.
    Gaussian {
        /// Outcome variable.
        outcome: String,
        /// `(variable, value bits)` set by intervention.
        interventions: Vec<(String, u64)>,
        /// `(variable, value bits)` recorded.
        observed: Vec<(String, u64)>,
    },
    /// The conditional probability of every level of a finite outcome.
    Finite {
        /// Outcome variable.
        outcome: String,
        /// `(variable, level)` set by intervention.
        interventions: Vec<(String, String)>,
        /// `(variable, level)` recorded.
        observed: Vec<(String, String)>,
    },
}

impl RedrawTargetWire {
    pub(super) fn to_target(&self) -> RedrawTarget {
        match self {
            Self::Gaussian { outcome, interventions, observed } => RedrawTarget::Gaussian {
                outcome: outcome.clone(),
                interventions: real_pairs(interventions),
                observed: real_pairs(observed),
            },
            Self::Finite { outcome, interventions, observed } => RedrawTarget::Finite {
                outcome: outcome.clone(),
                interventions: interventions.clone(),
                observed: observed.clone(),
            },
        }
    }

    pub(super) fn outcome(&self) -> &str {
        match self {
            Self::Gaussian { outcome, .. } | Self::Finite { outcome, .. } => outcome,
        }
    }

    pub(super) fn has_interventions(&self) -> bool {
        match self {
            Self::Gaussian { interventions, .. } => !interventions.is_empty(),
            Self::Finite { interventions, .. } => !interventions.is_empty(),
        }
    }
}

fn real_pairs(pairs: &[(String, u64)]) -> Vec<(String, f64)> {
    pairs.iter().map(|(n, b)| (n.clone(), f64::from_bits(*b))).collect()
}

pub(super) fn real_refs(pairs: &[(String, u64)]) -> Vec<(&str, f64)> {
    pairs.iter().map(|(n, b)| (n.as_str(), f64::from_bits(*b))).collect()
}

/// A linear aggregate of named variables, its weights as bit patterns.
#[derive(Clone, Debug, Eq, PartialEq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AggregateRowWire {
    /// The name of the aggregate, unique among the evidence of one query.
    pub name: String,
    /// `(variable, weight bits)`.
    pub terms: Vec<(String, u64)>,
}

impl AggregateRowWire {
    fn to_row(&self) -> AggregateRow {
        AggregateRow {
            name: self.name.clone(),
            terms: self.terms.iter().map(|(v, b)| (v.clone(), f64::from_bits(*b))).collect(),
        }
    }
}

/// Evidence on one aggregate of a continuous joint law.
#[derive(Clone, Debug, Eq, PartialEq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum AggregateEvidenceWire {
    /// The aggregate was recorded at a value, with an optional noise variance.
    Value {
        /// The aggregate.
        row: AggregateRowWire,
        /// The recorded value, as bits.
        value_bits: u64,
        /// The variance of the recording error, as bits; `None` for an exact recording.
        noise_variance_bits: Option<u64>,
    },
    /// The aggregate lies in an interval.
    Interval {
        /// The aggregate.
        row: AggregateRowWire,
        /// The lower bound, as bits (may be `-inf`).
        lower_bits: u64,
        /// The upper bound, as bits (may be `+inf`).
        upper_bits: u64,
    },
}

impl AggregateEvidenceWire {
    /// The name of the aggregate the evidence is about.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Value { row, .. } | Self::Interval { row, .. } => &row.name,
        }
    }

    pub(super) fn to_constraint(&self) -> AggregateConstraint {
        match self {
            Self::Value { row, value_bits, noise_variance_bits } => AggregateConstraint::Value {
                row: row.to_row(),
                value: f64::from_bits(*value_bits),
                noise_variance: noise_variance_bits.map(f64::from_bits),
            },
            Self::Interval { row, lower_bits, upper_bits } => AggregateConstraint::Interval {
                row: row.to_row(),
                lower: f64::from_bits(*lower_bits),
                upper: f64::from_bits(*upper_bits),
            },
        }
    }

    fn row_mut(&mut self) -> &mut AggregateRowWire {
        match self {
            Self::Value { row, .. } | Self::Interval { row, .. } => row,
        }
    }
}

/// The draws a query that applies its evidence to draws takes: their count and the seed of their
/// stream. They fix the draw set; they are not part of the identity of the law.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConditioningDrawsWire {
    /// Number of draws.
    pub draws: u32,
    /// Seed of the draw stream.
    pub seed: u64,
}

/// What is asked.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
#[allow(
    clippy::large_enum_variant,
    reason = "wire shape: boxing would change the serialized form and the public variant shape"
)]
pub enum ObservationQueryWire {
    /// `P(outcome | observed values)` on a composed finite model, optionally
    /// with one measured signal inverted through its measurement model.
    ConditionalOutcome {
        /// Outcome variable.
        outcome: String,
        /// `(variable, level)` recorded without error.
        observed: Vec<(String, String)>,
        /// One recorded indicator value, applied through its model.
        measured: Option<MeasuredSlotWire>,
    },
    /// `P(outcome | do(interventions))` on a composed finite model.
    InterventionalOutcome {
        /// Outcome variable.
        outcome: String,
        /// `(variable, level)` set by intervention.
        interventions: Vec<(String, String)>,
    },
    /// Both laws of one assignment from one model, reported side by side.
    ConditioningVersusIntervention {
        /// Outcome variable.
        outcome: String,
        /// `(variable, level)`, read once as observed and once as set.
        assignment: Vec<(String, String)>,
    },
    /// Which observed levels of a signal move an outcome probability across a
    /// threshold.
    ThresholdCrossing {
        /// Outcome variable.
        outcome: String,
        /// Outcome level whose probability is tracked.
        outcome_level: String,
        /// The signal variable.
        signal: String,
        /// Recorded values held fixed.
        background: Vec<(String, String)>,
        /// Threshold, as a bit pattern.
        threshold_bits: u64,
        /// `raise` or `lower`.
        direction: String,
    },
    /// `P(outcome | do(interventions), observed values)` on a composed
    /// linear-Gaussian model: the interventional joint Gaussian conditioned on
    /// the observed real values by the Schur complement of the observed block.
    /// Either list may be empty. Format version 2.
    GaussianOutcome {
        /// Outcome variable.
        outcome: String,
        /// `(variable, value bits)` set by intervention.
        interventions: Vec<(String, u64)>,
        /// `(variable, value bits)` recorded.
        observed: Vec<(String, u64)>,
    },
    /// The conditional joint law of a composed linear-Gaussian model, under
    /// `do(interventions)` when there are any, given single-variable values and evidence on
    /// linear aggregates of its variables (values with optional observation noise, and
    /// intervals). The result is the conditional law itself. Interval evidence is applied to
    /// draws and then needs `sampling`. Format version 5.
    GaussianAggregateOutcome {
        /// Outcome variable, whose mean and variance the result also answers.
        outcome: String,
        /// `(variable, value bits)` set by intervention.
        interventions: Vec<(String, u64)>,
        /// `(variable, value bits)` recorded exactly.
        observed: Vec<(String, u64)>,
        /// Evidence on aggregates.
        aggregates: Vec<AggregateEvidenceWire>,
        /// The draws the evidence is applied to, when it is applied to draws.
        sampling: Option<ConditioningDrawsWire>,
    },
    /// `P(outcome | do(interventions), observed values)` on a composed finite
    /// model: the truncated factorization conditioned on the recorded values,
    /// optionally with one measured signal inverted through its model. Format
    /// version 2.
    ConditionalInterventionalOutcome {
        /// Outcome variable.
        outcome: String,
        /// `(variable, level)` set by intervention.
        interventions: Vec<(String, String)>,
        /// `(variable, level)` recorded without error.
        observed: Vec<(String, String)>,
        /// One recorded indicator value, applied through its model.
        measured: Option<MeasuredSlotWire>,
    },
    /// A finite outcome conditional on several noisy indicators of the same
    /// construct, with measurement errors declared independent given that
    /// construct. May also condition an interventional world. Format version 3.
    JointMeasuredOutcome {
        /// Outcome variable.
        outcome: String,
        /// Assigned values before conditioning.
        interventions: Vec<(String, String)>,
        /// Values recorded without measurement error.
        observed: Vec<(String, String)>,
        /// At least two distinct recorded indicators of one construct.
        measured: Vec<MeasuredSlotWire>,
        /// Must be `conditionally_independent_given_construct`.
        dependence: String,
    },
    /// A finite outcome conditioned on several indicators with an explicitly
    /// dependent joint error law. Format version 4.
    DependentMeasuredOutcome {
        /// Outcome variable.
        outcome: String,
        /// Assigned values before conditioning.
        interventions: Vec<(String, String)>,
        /// Values recorded without error.
        observed: Vec<(String, String)>,
        /// Recorded indicator identity and level, in table order.
        measured: Vec<(String, String)>,
        /// Complete `P(indicator vector | construct)` table.
        error_law: DependentMeasurementWire,
    },
    /// The parameter uncertainty of a conditional functional by retained-data
    /// redraw: aligned posterior draws of the queried quantities. Format
    /// version 2.
    ParameterRedraw {
        /// The functional redrawn.
        target: RedrawTargetWire,
        /// The data the redrawn mechanisms were fitted from.
        retained: Vec<RetainedMechanismWire>,
        /// The priors.
        prior: RedrawPriorWire,
        /// Number of posterior draws.
        draws: u32,
        /// Seed of the draw streams.
        seed: u64,
    },
    /// Posterior of a declared finite hypothesis space after observations.
    FinitePosterior {
        /// Hypothesis names.
        hypotheses: Vec<String>,
        /// Prior probabilities, as bit patterns.
        prior_bits: Vec<u64>,
        /// Observation level names.
        observation_levels: Vec<String>,
        /// Row-major `[hypothesis][observation]` likelihood, as bit patterns.
        likelihood_bits: Vec<u64>,
        /// The observations (exchangeable).
        observations: Vec<String>,
    },
    /// Posterior of a declared Beta-Bernoulli model.
    ConjugatePosterior {
        /// Prior first shape, as bits.
        alpha_bits: u64,
        /// Prior second shape, as bits.
        beta_bits: u64,
        /// Successes observed.
        successes: u64,
        /// Failures observed.
        failures: u64,
    },
    /// The Bayes factor that moves a probability to a level.
    RequiredBayesFactor {
        /// Starting probability, as bits.
        prior_bits: u64,
        /// Target level, as bits.
        level_bits: u64,
        /// `raise` or `lower`.
        direction: String,
    },
    /// Readings of a binary signal needed to move a probability to a level.
    RequiredObservationsBinarySignal {
        /// Starting probability of the hypothesis, as bits.
        prior_bits: u64,
        /// Target level, as bits.
        level_bits: u64,
        /// `raise` or `lower`.
        direction: String,
        /// `P(positive reading | hypothesis)`, as bits.
        rate_given_hypothesis_bits: u64,
        /// `P(positive reading | complement)`, as bits.
        rate_given_complement_bits: u64,
        /// Largest observation count the solve may return.
        max_observations: u64,
    },
    /// Observations needed to move a Beta-Bernoulli predictive probability to
    /// a level.
    RequiredObservationsConjugate {
        /// Prior first shape, as bits.
        alpha_bits: u64,
        /// Prior second shape, as bits.
        beta_bits: u64,
        /// Target level, as bits.
        level_bits: u64,
        /// `raise` or `lower`.
        direction: String,
        /// Largest observation count the solve may return.
        max_observations: u64,
    },
}

impl ObservationQueryWire {
    /// The operation this query performs; part of the identity.
    #[must_use]
    pub fn operation(&self) -> &'static str {
        match self {
            Self::GaussianOutcome { interventions, observed, .. } => {
                match (interventions.is_empty(), observed.is_empty()) {
                    (true, _) => "conditioning",
                    (false, true) => "intervention",
                    (false, false) => "conditional_intervention",
                }
            }
            Self::GaussianAggregateOutcome { interventions, .. } => {
                if interventions.is_empty() {
                    "conditioning"
                } else {
                    "conditional_intervention"
                }
            }
            Self::ConditionalInterventionalOutcome { .. } => "conditional_intervention",
            Self::JointMeasuredOutcome { interventions, .. }
            | Self::DependentMeasuredOutcome { interventions, .. } => {
                if interventions.is_empty() {
                    "conditioning"
                } else {
                    "conditional_intervention"
                }
            }
            Self::ParameterRedraw { .. } => "parameter_redraw",
            Self::ConditionalOutcome { .. } => "conditioning",
            Self::InterventionalOutcome { .. } => "intervention",
            Self::ConditioningVersusIntervention { .. } => "conditioning_and_intervention",
            Self::ThresholdCrossing { .. } => "threshold_crossing",
            Self::FinitePosterior { .. } | Self::ConjugatePosterior { .. } => "posterior_update",
            Self::RequiredBayesFactor { .. }
            | Self::RequiredObservationsBinarySignal { .. }
            | Self::RequiredObservationsConjugate { .. } => "evidence_requirement",
        }
    }

    /// Whether the query runs on a composed causal model.
    #[must_use]
    pub const fn needs_composed_model(&self) -> bool {
        matches!(
            self,
            Self::ConditionalOutcome { .. }
                | Self::InterventionalOutcome { .. }
                | Self::ConditioningVersusIntervention { .. }
                | Self::ThresholdCrossing { .. }
                | Self::GaussianOutcome { .. }
                | Self::GaussianAggregateOutcome { .. }
                | Self::ConditionalInterventionalOutcome { .. }
                | Self::JointMeasuredOutcome { .. }
                | Self::DependentMeasuredOutcome { .. }
                | Self::ParameterRedraw { .. }
        )
    }

    /// Whether the query conditions a joint law on aggregate or interval evidence; it has its
    /// own format version and returns the conditional law.
    #[must_use]
    pub const fn is_aggregate(&self) -> bool {
        matches!(self, Self::GaussianAggregateOutcome { .. })
    }

    /// Whether the query is one of the general queries, carried in format
    /// version 2 under [`super::OBSERVATION_QUERY_GENERAL_FEATURE`].
    #[must_use]
    pub const fn is_general(&self) -> bool {
        matches!(
            self,
            Self::GaussianOutcome { .. }
                | Self::ConditionalInterventionalOutcome { .. }
                | Self::ParameterRedraw { .. }
        )
    }

    /// The joint noisy-indicator query requires its own scientific format.
    #[must_use]
    pub const fn is_joint_measured(&self) -> bool {
        matches!(self, Self::JointMeasuredOutcome { .. })
    }

    /// A complete dependent-error table has its own versioned scientific rule.
    #[must_use]
    pub const fn is_dependent_measured(&self) -> bool {
        matches!(self, Self::DependentMeasuredOutcome { .. })
    }

    /// This query with every assignment list in canonical (variable, level)
    /// order, so two declarations that differ only in listing order have one
    /// wire form and one identity. Results do not depend on the order.
    ///
    /// Assignment lists are sets (canonical form v2): an exact repeat of a
    /// `(variable, level)` pair is the same assignment and is written once. The
    /// evaluator refuses one variable assigned twice, so no sealed artifact
    /// carried a repeat and no stored identity changes.
    #[must_use]
    pub fn canonical(mut self) -> Self {
        match &mut self {
            Self::ConditionalOutcome { observed, .. } => assignments(observed),
            Self::InterventionalOutcome { interventions, .. } => assignments(interventions),
            Self::ConditioningVersusIntervention { assignment, .. } => assignments(assignment),
            Self::ThresholdCrossing { background, .. } => assignments(background),
            Self::GaussianOutcome { interventions, observed, .. } => {
                assignments(interventions);
                assignments(observed);
            }
            Self::GaussianAggregateOutcome { interventions, observed, aggregates, .. } => {
                assignments(interventions);
                assignments(observed);
                for evidence in aggregates.iter_mut() {
                    multiset_in_place(&mut evidence.row_mut().terms);
                }
                by_key_in_place(aggregates, |evidence| evidence.name().to_owned());
            }
            Self::ConditionalInterventionalOutcome { interventions, observed, .. } => {
                assignments(interventions);
                assignments(observed);
            }
            Self::JointMeasuredOutcome { interventions, observed, measured, .. } => {
                assignments(interventions);
                assignments(observed);
                by_key_in_place(measured, |outcome| outcome.indicator_id.clone());
            }
            Self::DependentMeasuredOutcome { interventions, observed, measured, .. } => {
                assignments(interventions);
                assignments(observed);
                multiset_in_place(measured);
            }
            Self::ParameterRedraw { target, retained, .. } => {
                match target {
                    RedrawTargetWire::Gaussian { interventions, observed, .. } => {
                        assignments(interventions);
                        assignments(observed);
                    }
                    RedrawTargetWire::Finite { interventions, observed, .. } => {
                        assignments(interventions);
                        assignments(observed);
                    }
                }
                for item in retained.iter_mut() {
                    if let RetainedMechanismWire::Table { rows, .. } = item {
                        for (configuration, counts) in rows.iter_mut() {
                            multiset_in_place(configuration);
                            multiset_in_place(counts);
                        }
                        multiset_in_place(rows);
                    }
                }
                by_key_in_place(retained, |mechanism| mechanism.variable().to_owned());
            }
            _ => {}
        }
        self
    }
}

/// An assignment list is a set: listing order does not matter and an exact repeat is written
/// once.
fn assignments<T: Ord>(items: &mut Vec<T>) {
    *items = canonical_order::set(std::mem::take(items));
}

/// A list whose repeats stay visible, so the evaluator's own refusal of a repeated item still
/// sees them.
fn multiset_in_place<T: Ord>(items: &mut Vec<T>) {
    *items = canonical_order::multiset(std::mem::take(items));
}

/// A list ordered by one key that is unique in an admitted query, then by the whole item, so a
/// repeated key (which the evaluator refuses) is ordered by what is written and never by
/// the caller's listing order.
fn by_key_in_place<T: Ord, K: Ord>(items: &mut Vec<T>, key: impl Fn(&T) -> K) {
    let keyed = std::mem::take(items).into_iter().map(|item| (key(&item), item)).collect();
    *items = canonical_order::multiset(keyed).into_iter().map(|(_, item)| item).collect();
}

pub(super) fn level_bits(levels: &[(String, f64)]) -> Vec<(String, u64)> {
    levels.iter().map(|(l, p)| (l.clone(), p.to_bits())).collect()
}

/// The stored result, as IEEE bit patterns.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ObservationResultWire {
    /// A conditional distribution.
    Conditional {
        /// Always `conditioning`.
        operation: String,
        /// `P(observed values)` (with the recorded indicator value, when one
        /// is applied), as bits.
        evidence_probability_bits: u64,
        /// `(level, probability bits)` of the outcome.
        levels: Vec<(String, u64)>,
        /// `(level, probability bits)` of the construct given a measured
        /// signal; `None` when no measured signal was applied.
        construct_posterior: Option<Vec<(String, u64)>>,
    },
    /// An interventional distribution.
    Interventional {
        /// Always `intervention`.
        operation: String,
        /// `(level, probability bits)` of the outcome.
        levels: Vec<(String, u64)>,
    },
    /// Both laws of one assignment.
    Paired {
        /// `P(assignment)` under the observational law, as bits.
        conditioning_evidence_bits: u64,
        /// Conditioning: `(level, probability bits)`.
        conditioning: Vec<(String, u64)>,
        /// Intervention: `(level, probability bits)`.
        intervention: Vec<(String, u64)>,
        /// Largest absolute difference over the outcome's levels, as bits.
        max_abs_difference_bits: u64,
    },
    /// The observed levels that cross a threshold.
    ThresholdCrossing {
        /// Probability of observing a crossing level, as bits.
        crossing_probability_bits: u64,
        /// `(signal level, P(level) bits, conditional bits, crosses)`.
        rows: Vec<(String, u64, u64, bool)>,
    },
    /// The Gaussian conditional law of one outcome.
    GaussianConditional {
        /// `conditioning`, `intervention` or `conditional_intervention`.
        operation: String,
        /// Conditional mean, as bits.
        mean_bits: u64,
        /// Conditional variance, as bits.
        variance_bits: u64,
        /// Log density of the observed values under their marginal law, as
        /// bits; `None` when nothing was observed.
        evidence_log_density_bits: Option<u64>,
    },
    /// The conditional joint law of every variable of a linear-Gaussian composition given
    /// aggregate and interval evidence, with the identity of the law.
    ConditionalLaw {
        /// `conditioning` or `conditional_intervention`.
        operation: String,
        /// The variables, in the order of the law's coordinates.
        variables: Vec<String>,
        /// Identity of the law that was conditioned (digest, lowercase hex).
        base_law_identity: String,
        /// Identity of the conditional law (digest, lowercase hex): derived from the base law
        /// identity and the evidence, not from the draw count or the seed.
        law_identity: String,
        /// The exact step, when the evidence held values a Gaussian law was conditioned on.
        exact: Option<ExactConditioningWire>,
        /// The law.
        law: ConditionalLawWire,
    },
    /// Aligned posterior draws of the queried quantities.
    ParameterDraws {
        /// Functional ids of the quantities, in column order.
        quantities: Vec<String>,
        /// Number of draws.
        draws: u32,
        /// The quantities under the composition's own numbers, as bits.
        point_bits: Vec<u64>,
        /// Draw-major values, as bits.
        values_bits: Vec<u64>,
        /// Alignment identity of the draws (the distribution artifact's).
        alignment_identity: String,
        /// Always `uncalibrated_spread`: the draws are exact posterior draws and
        /// make no coverage statement.
        reading: String,
    },
    /// A finite posterior.
    FinitePosterior {
        /// `(hypothesis, posterior bits)`.
        posterior: Vec<(String, u64)>,
        /// Log evidence, as bits.
        log_evidence_bits: u64,
        /// Evidence probability, as bits.
        evidence_probability_bits: u64,
        /// `(observation level, predictive bits)`.
        predictive: Vec<(String, u64)>,
    },
    /// A conjugate posterior.
    ConjugatePosterior {
        /// Posterior first shape, as bits.
        alpha_bits: u64,
        /// Posterior second shape, as bits.
        beta_bits: u64,
        /// Predictive probability of the next success, as bits.
        predictive_success_bits: u64,
    },
    /// A required Bayes factor.
    RequiredBayesFactor {
        /// The factor, as bits.
        factor_bits: u64,
        /// No evidence is needed.
        already_satisfied: bool,
    },
    /// A required observation count.
    RequiredObservations {
        /// Smallest count that reaches the level.
        observations: u64,
        /// The probability at that count, as bits.
        value_bits: u64,
        /// No observation is needed.
        already_satisfied: bool,
        /// Bayes factor of one reading, as bits, for a likelihood-ratio route.
        bayes_factor_bits: Option<u64>,
    },
}

/// The exact step of a conditional law: values a Gaussian law was conditioned on.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExactConditioningWire {
    /// Rank of the evidence covariance.
    pub rank: u32,
    /// Log density of the evidence on the range of its covariance, as bits.
    pub log_evidence_density_bits: u64,
}

/// What the last evidence weight of a sampled law estimates, as bits.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum DrawEvidenceWire {
    /// Interval evidence: the weighted fraction of draws that satisfy it and its binomial
    /// standard error.
    Probability {
        /// The estimate.
        estimate_bits: u64,
        /// The standard error.
        standard_error_bits: u64,
    },
    /// Value evidence with declared noise: the log of the mean likelihood over the draws.
    LogMarginalLikelihood {
        /// The estimate.
        estimate_bits: u64,
    },
}

/// The conditional law, as bit patterns.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ConditionalLawWire {
    /// A Gaussian law on the declared-model normality basis.
    Gaussian {
        /// The mean over the variables, as bits.
        mean_bits: Vec<u64>,
        /// The row-major covariance, as bits.
        covariance_bits: Vec<u64>,
    },
    /// Draws carrying importance weights: a sampled law, whose every statement is empirical.
    Draws {
        /// Number of draws.
        draws: u32,
        /// Draw-major values, as bits.
        values_bits: Vec<u64>,
        /// Normalised weight of every draw, as bits.
        weights_bits: Vec<u64>,
        /// Digest of the alignment key the weighted draws carry (lowercase hex): they are rows
        /// of one joint law only under this key.
        alignment_digest: String,
        /// The Kish effective sample size, as bits.
        effective_sample_size_bits: u64,
        /// What the last evidence weight estimates.
        evidence: DrawEvidenceWire,
        /// Weighted mean of every variable, as bits.
        means_bits: Vec<u64>,
        /// Self-normalised Monte Carlo standard error of every mean, as bits.
        standard_errors_bits: Vec<u64>,
    },
}

/// How far a replayed number may sit from the stored one.
///
/// Parameter redraws and the log, exp and gamma functions of the posterior queries run on
/// the platform's math library, which differs between operating systems in the last
/// digits. An artifact sealed on one platform therefore replays within this tolerance, not
/// bit for bit; integers, labels, counts and flags still match exactly. Identical bit
/// patterns always match, so a same-platform replay stays exact, including non-finite
/// values.
const OBSERVATION_REPLAY: ReplayTolerance =
    ReplayTolerance::new(1e-9, ReplayScale::LargerOrOne, ReplayNonFinite::SameBits);

fn bits_close(stored: u64, replayed: u64) -> bool {
    OBSERVATION_REPLAY.close(f64::from_bits(stored), f64::from_bits(replayed))
}

fn all_bits_close(stored: &[u64], replayed: &[u64]) -> bool {
    stored.len() == replayed.len() && stored.iter().zip(replayed).all(|(s, r)| bits_close(*s, *r))
}

fn optional_bits_close(stored: Option<u64>, replayed: Option<u64>) -> bool {
    match (stored, replayed) {
        (Some(s), Some(r)) => bits_close(s, r),
        (None, None) => true,
        _ => false,
    }
}

fn levels_close(stored: &[(String, u64)], replayed: &[(String, u64)]) -> bool {
    stored.len() == replayed.len()
        && stored.iter().zip(replayed).all(|(s, r)| s.0 == r.0 && bits_close(s.1, r.1))
}

fn optional_levels_close(
    stored: Option<&Vec<(String, u64)>>,
    replayed: Option<&Vec<(String, u64)>>,
) -> bool {
    match (stored, replayed) {
        (Some(s), Some(r)) => levels_close(s, r),
        (None, None) => true,
        _ => false,
    }
}

impl ConditionalLawWire {
    /// Whether this stored law is the replay of `replayed`: the same kind, exactly equal counts
    /// and digests and numbers within [`OBSERVATION_REPLAY`].
    fn replays_as(&self, replayed: &Self) -> bool {
        match (self, replayed) {
            (
                Self::Gaussian { mean_bits: sm, covariance_bits: sc },
                Self::Gaussian { mean_bits: rm, covariance_bits: rc },
            ) => all_bits_close(sm, rm) && all_bits_close(sc, rc),
            (
                Self::Draws {
                    draws: sd,
                    values_bits: sv,
                    weights_bits: sw,
                    alignment_digest: sa,
                    effective_sample_size_bits: se,
                    evidence: sev,
                    means_bits: sm,
                    standard_errors_bits: ss,
                },
                Self::Draws {
                    draws: rd,
                    values_bits: rv,
                    weights_bits: rw,
                    alignment_digest: ra,
                    effective_sample_size_bits: re,
                    evidence: rev,
                    means_bits: rm,
                    standard_errors_bits: rs,
                },
            ) => {
                sd == rd
                    && sa == ra
                    && all_bits_close(sv, rv)
                    && all_bits_close(sw, rw)
                    && bits_close(*se, *re)
                    && all_bits_close(sm, rm)
                    && all_bits_close(ss, rs)
                    && match (sev, rev) {
                        (
                            DrawEvidenceWire::Probability {
                                estimate_bits: se,
                                standard_error_bits: ss,
                            },
                            DrawEvidenceWire::Probability {
                                estimate_bits: re,
                                standard_error_bits: rs,
                            },
                        ) => bits_close(*se, *re) && bits_close(*ss, *rs),
                        (
                            DrawEvidenceWire::LogMarginalLikelihood { estimate_bits: s },
                            DrawEvidenceWire::LogMarginalLikelihood { estimate_bits: r },
                        ) => bits_close(*s, *r),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// Check the counts of a stored law against its variables before anything is allocated
    /// from them: every vector holds the number of values its declared shape needs.
    pub(super) fn shape_is_consistent(&self, variables: usize) -> bool {
        match self {
            Self::Gaussian { mean_bits, covariance_bits } => {
                mean_bits.len() == variables
                    && variables.checked_mul(variables) == Some(covariance_bits.len())
            }
            Self::Draws {
                draws,
                values_bits,
                weights_bits,
                means_bits,
                standard_errors_bits,
                ..
            } => {
                let rows = *draws as usize;
                rows > 0
                    && rows.checked_mul(variables) == Some(values_bits.len())
                    && weights_bits.len() == rows
                    && means_bits.len() == variables
                    && standard_errors_bits.len() == variables
            }
        }
    }
}

/// The reading of an evidence-requirement result on the log scale: whether its Bayes factor
/// is representable and the log factor the query implies.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvidenceReading {
    /// `finite`, `overflow`, `underflow`, `infinite`, `zero`, `not_needed`, `not_applicable`
    /// or `unavailable`.
    pub status: &'static str,
    /// The natural log of the Bayes factor, when it is defined.
    pub log_factor: Option<f64>,
}

/// Whether a Bayes factor is representable: `overflow` at infinity, `underflow` at zero.
#[doc(hidden)]
#[must_use]
pub fn bayes_factor_range_status(factor: f64) -> &'static str {
    if factor.is_infinite() {
        "overflow"
    } else if factor == 0.0 {
        "underflow"
    } else {
        "finite"
    }
}

impl ObservationResultWire {
    /// The log-scale reading of an evidence-requirement result under the query that asked for
    /// it; `None` for a result that is not one or whose query is absent or of another kind
    /// (a required Bayes factor reads only under its own query).
    #[doc(hidden)]
    #[must_use]
    pub fn evidence_reading(
        &self,
        query: Option<&ObservationQueryWire>,
    ) -> Option<EvidenceReading> {
        match self {
            Self::RequiredBayesFactor { factor_bits, already_satisfied } => {
                let Some(ObservationQueryWire::RequiredBayesFactor {
                    prior_bits, level_bits, ..
                }) = query
                else {
                    return None;
                };
                let log_factor = if *already_satisfied {
                    0.0
                } else {
                    let prior = f64::from_bits(*prior_bits);
                    let level = f64::from_bits(*level_bits);
                    (level.ln() - (-level).ln_1p()) - (prior.ln() - (-prior).ln_1p())
                };
                Some(EvidenceReading {
                    status: bayes_factor_range_status(f64::from_bits(*factor_bits)),
                    log_factor: Some(log_factor),
                })
            }
            Self::RequiredObservations { bayes_factor_bits, .. } => {
                let factor = bayes_factor_bits.map(f64::from_bits);
                let (status, log_factor) = match (factor, query) {
                    (None, Some(ObservationQueryWire::RequiredObservationsBinarySignal { .. })) => {
                        ("not_needed", None)
                    }
                    (None, _) => ("not_applicable", None),
                    (
                        Some(value),
                        Some(ObservationQueryWire::RequiredObservationsBinarySignal {
                            direction,
                            rate_given_hypothesis_bits,
                            rate_given_complement_bits,
                            ..
                        }),
                    ) => {
                        let h = f64::from_bits(*rate_given_hypothesis_bits);
                        let c = f64::from_bits(*rate_given_complement_bits);
                        let (num, den) =
                            if direction == "raise" { (h, c) } else { (1.0 - h, 1.0 - c) };
                        if den == 0.0 {
                            ("infinite", None)
                        } else if num == 0.0 {
                            ("zero", None)
                        } else {
                            (bayes_factor_range_status(value), Some(num.ln() - den.ln()))
                        }
                    }
                    (Some(_), _) => ("unavailable", None),
                };
                Some(EvidenceReading { status, log_factor })
            }
            _ => None,
        }
    }

    /// Whether this stored result is the replay of `replayed`: the same variant, exactly
    /// equal discrete fields and numbers within [`OBSERVATION_REPLAY`].
    #[must_use]
    #[allow(
        clippy::too_many_lines,
        reason = "one arm per result variant keeps the field-by-field comparison reviewable"
    )]
    pub(super) fn replays_as(&self, replayed: &Self) -> bool {
        match (self, replayed) {
            (
                Self::Conditional {
                    operation: so,
                    evidence_probability_bits: se,
                    levels: sl,
                    construct_posterior: sc,
                },
                Self::Conditional {
                    operation: ro,
                    evidence_probability_bits: re,
                    levels: rl,
                    construct_posterior: rc,
                },
            ) => {
                so == ro
                    && bits_close(*se, *re)
                    && levels_close(sl, rl)
                    && optional_levels_close(sc.as_ref(), rc.as_ref())
            }
            (
                Self::Interventional { operation: so, levels: sl },
                Self::Interventional { operation: ro, levels: rl },
            ) => so == ro && levels_close(sl, rl),
            (
                Self::Paired {
                    conditioning_evidence_bits: se,
                    conditioning: sc,
                    intervention: si,
                    max_abs_difference_bits: sm,
                },
                Self::Paired {
                    conditioning_evidence_bits: re,
                    conditioning: rc,
                    intervention: ri,
                    max_abs_difference_bits: rm,
                },
            ) => {
                bits_close(*se, *re)
                    && levels_close(sc, rc)
                    && levels_close(si, ri)
                    && bits_close(*sm, *rm)
            }
            (
                Self::ThresholdCrossing { crossing_probability_bits: sp, rows: sr },
                Self::ThresholdCrossing { crossing_probability_bits: rp, rows: rr },
            ) => {
                bits_close(*sp, *rp)
                    && sr.len() == rr.len()
                    && sr.iter().zip(rr).all(|(s, r)| {
                        s.0 == r.0 && bits_close(s.1, r.1) && bits_close(s.2, r.2) && s.3 == r.3
                    })
            }
            (
                Self::GaussianConditional {
                    operation: so,
                    mean_bits: sm,
                    variance_bits: sv,
                    evidence_log_density_bits: sd,
                },
                Self::GaussianConditional {
                    operation: ro,
                    mean_bits: rm,
                    variance_bits: rv,
                    evidence_log_density_bits: rd,
                },
            ) => {
                so == ro
                    && bits_close(*sm, *rm)
                    && bits_close(*sv, *rv)
                    && optional_bits_close(*sd, *rd)
            }
            (
                Self::ConditionalLaw {
                    operation: so,
                    variables: sv,
                    base_law_identity: sb,
                    law_identity: si,
                    exact: se,
                    law: sl,
                },
                Self::ConditionalLaw {
                    operation: ro,
                    variables: rv,
                    base_law_identity: rb,
                    law_identity: ri,
                    exact: re,
                    law: rl,
                },
            ) => {
                so == ro
                    && sv == rv
                    && sb == rb
                    && si == ri
                    && match (se, re) {
                        (Some(s), Some(r)) => {
                            s.rank == r.rank
                                && bits_close(
                                    s.log_evidence_density_bits,
                                    r.log_evidence_density_bits,
                                )
                        }
                        (None, None) => true,
                        _ => false,
                    }
                    && sl.replays_as(rl)
            }
            (
                Self::ParameterDraws {
                    quantities: sq,
                    draws: sd,
                    point_bits: sp,
                    values_bits: sv,
                    alignment_identity: sa,
                    reading: sr,
                },
                Self::ParameterDraws {
                    quantities: rq,
                    draws: rd,
                    point_bits: rp,
                    values_bits: rv,
                    alignment_identity: ra,
                    reading: rr,
                },
            ) => {
                sq == rq
                    && sd == rd
                    && sa == ra
                    && sr == rr
                    && all_bits_close(sp, rp)
                    && all_bits_close(sv, rv)
            }
            (
                Self::FinitePosterior {
                    posterior: sp,
                    log_evidence_bits: sl,
                    evidence_probability_bits: se,
                    predictive: sd,
                },
                Self::FinitePosterior {
                    posterior: rp,
                    log_evidence_bits: rl,
                    evidence_probability_bits: re,
                    predictive: rd,
                },
            ) => {
                levels_close(sp, rp)
                    && bits_close(*sl, *rl)
                    && bits_close(*se, *re)
                    && levels_close(sd, rd)
            }
            (
                Self::ConjugatePosterior {
                    alpha_bits: sa,
                    beta_bits: sb,
                    predictive_success_bits: sp,
                },
                Self::ConjugatePosterior {
                    alpha_bits: ra,
                    beta_bits: rb,
                    predictive_success_bits: rp,
                },
            ) => bits_close(*sa, *ra) && bits_close(*sb, *rb) && bits_close(*sp, *rp),
            (
                Self::RequiredBayesFactor { factor_bits: sf, already_satisfied: ss },
                Self::RequiredBayesFactor { factor_bits: rf, already_satisfied: rs },
            ) => ss == rs && bits_close(*sf, *rf),
            (
                Self::RequiredObservations {
                    observations: so,
                    value_bits: sv,
                    already_satisfied: ss,
                    bayes_factor_bits: sb,
                },
                Self::RequiredObservations {
                    observations: ro,
                    value_bits: rv,
                    already_satisfied: rs,
                    bayes_factor_bits: rb,
                },
            ) => so == ro && ss == rs && bits_close(*sv, *rv) && optional_bits_close(*sb, *rb),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tie_order_tests {
    use super::*;
    use crate::identity_site_laws::permutations;

    /// Evidence on one aggregate listed twice (the evaluator refuses it) is ordered by what is
    /// written, so no listing order of the tied items reaches the canonical query.
    #[test]
    fn tied_aggregate_evidence_has_one_order() {
        let row = |name: &str, weight: f64| AggregateRowWire {
            name: name.into(),
            terms: vec![("x".into(), weight.to_bits())],
        };
        let evidence = vec![
            AggregateEvidenceWire::Value {
                row: row("a", 1.0),
                value_bits: 2.0f64.to_bits(),
                noise_variance_bits: None,
            },
            AggregateEvidenceWire::Value {
                row: row("a", 1.0),
                value_bits: 3.0f64.to_bits(),
                noise_variance_bits: None,
            },
            AggregateEvidenceWire::Interval {
                row: row("a", 1.0),
                lower_bits: 0.0f64.to_bits(),
                upper_bits: 1.0f64.to_bits(),
            },
            AggregateEvidenceWire::Value {
                row: row("b", 1.0),
                value_bits: 1.0f64.to_bits(),
                noise_variance_bits: None,
            },
        ];
        let ordered = |items: Vec<AggregateEvidenceWire>| {
            let mut items = items;
            by_key_in_place(&mut items, |e| e.name().to_owned());
            items
        };
        let reference = ordered(evidence.clone());
        for permuted in permutations(&evidence) {
            assert_eq!(ordered(permuted), reference);
        }
    }
}
