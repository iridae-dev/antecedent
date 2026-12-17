//! Observation-conditioned queries on exact finite laws and declared Bayes
//! models.
//!
//! Conditioning on an observed value and intervening on a variable are two
//! different operations. On a composed finite model both are computable and
//! they generally disagree: `P(Y | S = s)` reads the observational law and
//! keeps every association between `S` and `Y`, including the one a common
//! cause creates, while `P(Y | do(S = s))` is the truncated factorization that
//! cuts the arrows into `S`. This module computes each from the same
//! [`ComposedFinite`] model and never lets one stand in for the other.
//!
//! # Queries
//!
//! - [`condition`]: the exact conditional distribution of an outcome given
//!   recorded values, with the probability of the evidence.
//! - [`intervene`] and [`conditioning_and_intervention`]: the interventional
//!   distribution, and both laws for the same assignment side by side.
//! - [`condition_on_measured`]: conditioning on the *recorded value of an
//!   indicator* of a construct through the indicator's declared likelihood
//!   `P(recorded | construct)`. The construct's posterior is the Bayes
//!   inversion of that likelihood against the model's own law; the recorded
//!   value is never treated as the construct. The indicator is assumed
//!   conditionally independent of every other model variable given the
//!   construct (non-differential error), which is the premise the caller
//!   declares.
//! - [`threshold_crossing_observations`]: which observed levels of a signal
//!   move an outcome probability to or past a declared level, and how likely
//!   such an observation is.
//! - [`FiniteBayesModel`] and [`BetaBernoulli`]: the posterior of a declared
//!   finite hypothesis space and of a declared conjugate (Beta-Bernoulli)
//!   model after new evidence.
//! - [`required_bayes_factor`], [`observations_required_binary_signal`] and
//!   [`observations_required_conjugate`]: exact solves for the evidence that
//!   moves a posterior probability to a declared level. A level that no
//!   admissible evidence reaches is [`ObservationQueryError::LevelUnreachable`]
//!   and states the most extreme value that is reachable.
//!
//! # Boundary
//!
//! Every value is exact given the declared model; nothing here is a
//! statement about how often a sample-fitted model is right. A posterior or
//! decision probability read from a model fitted to a sample is a point value,
//! labelled so by the caller; no interval or calibration is produced here.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeSet, HashMap};

use antecedent_core::ExecutionContext;

use crate::compose::{
    ComposedFinite, ComposedLinearGaussian, CompositionError, FiniteLaw, GaussianConditioningError,
};
use antecedent_core::named_variants;

/// Former bound on the observation count an evidence-requirement solve may search or return.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced; the fit work limit bounds the search; removed in 4.0"
)]
pub const MAX_REQUIRED_OBSERVATIONS: u64 = 1 << 24;
/// Former bound on the hypotheses of a declared finite Bayes model.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced; the memory limit and fit work limit bound the table; removed in 4.0"
)]
pub const MAX_BAYES_HYPOTHESES: usize = 4096;
/// Former bound on the observation levels of a declared finite Bayes model.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced; the memory limit and fit work limit bound the table; removed in 4.0"
)]
pub const MAX_BAYES_OBSERVATION_LEVELS: usize = 4096;
/// Former bound on the likelihood-table cells of a declared finite Bayes model.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced; the memory limit and fit work limit bound the table; removed in 4.0"
)]
pub const MAX_BAYES_TABLE_CELLS: usize = 1 << 22;

/// Refuse `values` `f64` table entries that the active workflow's memory limit cannot hold or
/// whose scan passes its fit work limit (the finite default work limit applies outside a
/// workflow).
fn admit_table(values: usize, what: &'static str) -> Result<(), ObservationQueryError> {
    let values = values as u64;
    let bytes = values.saturating_mul(8);
    if let Some(bound) =
        antecedent_core::numerical_admission::memory_limit_bytes().filter(|limit| bytes > *limit)
    {
        return Err(ObservationQueryError::ResourceLimit {
            what,
            limit: "memory limit in bytes",
            value: bytes,
            bound,
        });
    }
    let bound = antecedent_core::numerical_admission::fit_work_limit();
    if values > bound {
        return Err(ObservationQueryError::ResourceLimit {
            what,
            limit: "fit work limit",
            value: values,
            bound,
        });
    }
    Ok(())
}
/// The former fixed budget on one posterior update's work. The update is now charged to the
/// execution context's fit work limit, so this value no longer bounds anything.
#[deprecated(
    since = "3.1.0",
    note = "the update is charged to the context's fit work limit; removed in 4.0"
)]
pub const MAX_BAYES_UPDATE_WORK: u64 = 1 << 32;
/// Slack, in log-odds (or probability for the conjugate solve), within which a
/// level counts as reached. The boundary itself is reached.
pub const LEVEL_TOLERANCE: f64 = 1e-12;
/// Slack allowed when a declared distribution is checked to sum to one.
pub const SIMPLEX_TOLERANCE: f64 = 1e-9;

/// Which way a probability is asked to move.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Direction {
    /// Reach the level or exceed it.
    Raise,
    /// Reach the level or fall below it.
    Lower,
}

named_variants! {
    Direction {
        Raise => "raise",
        Lower => "lower",
    }
}

/// Why no admissible evidence reaches a declared level.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum UnreachableBound {
    /// The declared signal does not move the probability in the requested
    /// direction (its likelihood ratio does not favor that direction, or it
    /// carries no information).
    SignalDoesNotMove,
    /// The level is reachable only with more observations than the declared
    /// bound allows.
    ObservationBudget {
        /// The declared bound.
        max_observations: u64,
    },
    /// No observable level of the signal moves the conditional probability to
    /// the level.
    NoObservationCrosses,
}

/// Why an observation query could not be answered.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ObservationQueryError {
    /// A named variable is not in the model.
    #[error("unknown variable `{0}`")]
    UnknownVariable(String),
    /// A named level is not a level of the variable.
    #[error("unknown level `{level}` of `{variable}`")]
    UnknownLevel {
        /// Variable (or `observation` for a Bayes model's observation level).
        variable: String,
        /// The unknown level.
        level: String,
    },
    /// A variable is assigned more than once.
    #[error("variable `{0}` is assigned more than once")]
    RepeatedVariable(String),
    /// The outcome is also one of the observed values.
    #[error("outcome `{0}` is also conditioned on")]
    OutcomeObserved(String),
    /// The construct is also conditioned on directly alongside its indicator.
    #[error("construct `{0}` is also conditioned on directly")]
    ConstructObserved(String),
    /// The observed evidence has probability zero under the model, so the
    /// conditional law is undefined.
    #[error("the observed evidence has probability zero under the declared model")]
    ZeroProbabilityEvidence,
    /// A declaration is malformed.
    #[error("invalid declaration: {0}")]
    Invalid(&'static str),
    /// A declared table is larger than the execution context admits.
    #[error("{what}: {value} exceeds the {limit} of {bound}")]
    ResourceLimit {
        /// The table that was refused.
        what: &'static str,
        /// The limit that refused it (`memory limit bytes` or `fit work limit`).
        limit: &'static str,
        /// The amount the table needs (bytes or operations).
        value: u64,
        /// The limit's value.
        bound: u64,
    },
    /// No admissible evidence reaches the level.
    #[error(
        "level {level} cannot be reached ({direction:?}); the most extreme reachable value is {extremum}"
    )]
    LevelUnreachable {
        /// The requested level.
        level: f64,
        /// The most extreme value that is reachable: a supremum when raising,
        /// an infimum when lowering.
        extremum: f64,
        /// The requested direction.
        direction: Direction,
        /// Why the level is out of reach.
        bound: UnreachableBound,
    },
    /// A variable is both observed and intervened on; the observation of a
    /// variable whose mechanism was removed carries no information about the
    /// rest of the model.
    #[error("variable `{0}` is both observed and intervened on")]
    ObservedAndIntervened(String),
    /// The observed real values have a singular joint covariance under the
    /// model, so no conditional law is defined for them.
    #[error("the observed values have a singular covariance under the model")]
    EvidenceSingular,
    /// Cancellation was observed at a work boundary.
    #[error("observation query cancelled")]
    Cancelled,
    /// The underlying composed model refused.
    #[error("composed model: {0}")]
    Composition(CompositionError),
}

fn composition(error: CompositionError) -> ObservationQueryError {
    match error {
        CompositionError::Cancelled => ObservationQueryError::Cancelled,
        other => ObservationQueryError::Composition(other),
    }
}

fn variable_index(law: &FiniteLaw, name: &str) -> Result<usize, ObservationQueryError> {
    law.variables()
        .iter()
        .position(|v| v == name)
        .ok_or_else(|| ObservationQueryError::UnknownVariable(name.to_owned()))
}

fn level_index(
    law: &FiniteLaw,
    variable: usize,
    level: &str,
) -> Result<usize, ObservationQueryError> {
    law.levels()[variable].iter().position(|l| l == level).ok_or_else(|| {
        ObservationQueryError::UnknownLevel {
            variable: law.variables()[variable].clone(),
            level: level.to_owned(),
        }
    })
}

/// `(variable index, level index)` of each assignment; a variable twice is refused.
fn resolve_assignments(
    law: &FiniteLaw,
    assignments: &[(&str, &str)],
) -> Result<Vec<(usize, usize)>, ObservationQueryError> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(assignments.len());
    for &(variable, level) in assignments {
        let v = variable_index(law, variable)?;
        if !seen.insert(v) {
            return Err(ObservationQueryError::RepeatedVariable(variable.to_owned()));
        }
        out.push((v, level_index(law, v, level)?));
    }
    Ok(out)
}

/// Sum the law over every state matching `fixed`, bucketed by the levels of
/// `bucket_vars` (row-major in the order given).
fn bucketed(
    law: &FiniteLaw,
    bucket_vars: &[usize],
    fixed: &[(usize, usize)],
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, ObservationQueryError> {
    let n = law.variables().len();
    let widths: Vec<usize> = law.levels().iter().map(Vec::len).collect();
    let mut strides = vec![1_usize; n];
    for i in (0..n.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * widths[i + 1];
    }
    let mut out = vec![0.0_f64; bucket_vars.iter().map(|&b| widths[b]).product::<usize>()];
    for (state, &p) in law.probabilities().iter().enumerate() {
        if state % 4096 == 4095 && ctx.cancellation.is_cancelled() {
            return Err(ObservationQueryError::Cancelled);
        }
        if p <= 0.0 {
            continue;
        }
        if fixed.iter().any(|&(v, l)| (state / strides[v]) % widths[v] != l) {
            continue;
        }
        let mut slot = 0_usize;
        for &b in bucket_vars {
            slot = slot * widths[b] + (state / strides[b]) % widths[b];
        }
        out[slot] += p;
    }
    Ok(out)
}

fn named_levels(law: &FiniteLaw, variable: usize, values: &[f64]) -> Vec<(String, f64)> {
    law.levels()[variable].iter().cloned().zip(values.iter().copied()).collect()
}

fn check_open_probability(name: &'static str, value: f64) -> Result<(), ObservationQueryError> {
    if value.is_finite() && value > 0.0 && value < 1.0 {
        Ok(())
    } else {
        Err(ObservationQueryError::Invalid(name))
    }
}

fn check_closed_probability(name: &'static str, value: f64) -> Result<(), ObservationQueryError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(ObservationQueryError::Invalid(name))
    }
}

fn log_odds(p: f64) -> f64 {
    p.ln() - (-p).ln_1p()
}

fn from_log_odds(lo: f64) -> f64 {
    1.0 / (1.0 + (-lo).exp())
}

// ------------------------------------------------------------- conditioning

/// The exact conditional distribution of an outcome given recorded values.
#[derive(Clone, Debug, PartialEq)]
pub struct ConditionalDistribution {
    /// The outcome variable.
    pub outcome: String,
    /// Probability of the evidence under the model, `P(observed)`.
    pub evidence_probability: f64,
    /// `(level, P(outcome = level | observed))` in the model's level order.
    pub levels: Vec<(String, f64)>,
}

/// `P(outcome | observed)` on an exact finite law.
///
/// # Errors
/// An unknown variable or level, a variable assigned twice, the outcome among
/// the observed variables, evidence of probability zero, or cancellation.
pub fn condition(
    law: &FiniteLaw,
    outcome: &str,
    observed: &[(&str, &str)],
    ctx: &ExecutionContext,
) -> Result<ConditionalDistribution, ObservationQueryError> {
    let y = variable_index(law, outcome)?;
    let fixed = resolve_assignments(law, observed)?;
    if fixed.iter().any(|&(v, _)| v == y) {
        return Err(ObservationQueryError::OutcomeObserved(outcome.to_owned()));
    }
    let joint = bucketed(law, &[y], &fixed, ctx)?;
    let evidence: f64 = joint.iter().sum();
    if evidence.is_nan() || evidence <= 0.0 {
        return Err(ObservationQueryError::ZeroProbabilityEvidence);
    }
    let conditional: Vec<f64> = joint.iter().map(|p| p / evidence).collect();
    Ok(ConditionalDistribution {
        outcome: outcome.to_owned(),
        evidence_probability: evidence,
        levels: named_levels(law, y, &conditional),
    })
}

/// `P(outcome | do(interventions))` by truncated factorization of the model.
///
/// # Errors
/// An unknown variable or level, a variable intervened on twice, or
/// cancellation.
pub fn intervene(
    model: &ComposedFinite,
    outcome: &str,
    interventions: &[(&str, &str)],
    ctx: &ExecutionContext,
) -> Result<Vec<(String, f64)>, ObservationQueryError> {
    // Resolve every named variable and level against the model's own law first, so an
    // unknown name is a typed refusal and not a generic composition message.
    let observational = model.law(&[], ctx).map_err(composition)?;
    resolve_assignments(&observational, interventions)?;
    let law = model.law(interventions, ctx).map_err(composition)?;
    let y = variable_index(&law, outcome)?;
    let probabilities = bucketed(&law, &[y], &[], ctx)?;
    Ok(named_levels(&law, y, &probabilities))
}

/// Conditioning and intervention on one assignment, from one model.
#[derive(Clone, Debug, PartialEq)]
pub struct ConditioningInterventionPair {
    /// `P(outcome | assignment)` from the observational law.
    pub conditioning: ConditionalDistribution,
    /// `P(outcome | do(assignment))` from the truncated factorization.
    pub intervention: Vec<(String, f64)>,
    /// Largest absolute difference between the two over the outcome's levels.
    pub max_abs_difference: f64,
}

/// Both `P(outcome | assignment)` and `P(outcome | do(assignment))` for the
/// same assignment on the same model. Where a common cause of the assigned
/// variables and the outcome is in the model the two differ; where it is not
/// they agree; the pair reports which, and never substitutes one for the other.
///
/// # Errors
/// As [`condition`] and [`intervene`].
pub fn conditioning_and_intervention(
    model: &ComposedFinite,
    outcome: &str,
    assignment: &[(&str, &str)],
    ctx: &ExecutionContext,
) -> Result<ConditioningInterventionPair, ObservationQueryError> {
    let observational = model.law(&[], ctx).map_err(composition)?;
    let conditioning = condition(&observational, outcome, assignment, ctx)?;
    let intervention = intervene(model, outcome, assignment, ctx)?;
    let max_abs_difference = conditioning
        .levels
        .iter()
        .zip(&intervention)
        .map(|((_, a), (_, b))| (a - b).abs())
        .fold(0.0_f64, f64::max);
    Ok(ConditioningInterventionPair { conditioning, intervention, max_abs_difference })
}

// ------------------------------------------- observation after intervention

/// The exact joint law under `do(interventions)`, for conditioning on values
/// observed afterwards.
///
/// The composition of the truncated factorization with [`condition`] is the
/// law `P(y | do(s), z)`: the mechanism of every intervened variable is removed
/// and the remaining model is then conditioned on the recorded values `z`. It
/// is sound when no recorded variable is itself intervened on (a variable whose
/// mechanism was cut is set, not observed). Recorded descendants of the
/// intervention are informative about the unobserved causes of the outcome;
/// recorded ancestors are not changed by the intervention.
///
/// # Errors
/// An unknown variable or level, a variable intervened on twice, a variable
/// that is both recorded and intervened on
/// ([`ObservationQueryError::ObservedAndIntervened`]), or cancellation.
pub fn intervened_law(
    model: &ComposedFinite,
    interventions: &[(&str, &str)],
    observed: &[(&str, &str)],
    ctx: &ExecutionContext,
) -> Result<FiniteLaw, ObservationQueryError> {
    let observational = model.law(&[], ctx).map_err(composition)?;
    resolve_assignments(&observational, interventions)?;
    resolve_assignments(&observational, observed)?;
    if let Some(&(variable, _)) =
        observed.iter().find(|(v, _)| interventions.iter().any(|(i, _)| i == v))
    {
        return Err(ObservationQueryError::ObservedAndIntervened(variable.to_owned()));
    }
    model.law(interventions, ctx).map_err(composition)
}

/// `P(outcome | do(interventions), observed values)` on a composed finite
/// model: the interventional law, conditioned on the recorded values.
///
/// # Errors
/// As [`intervened_law`] and [`condition`].
pub fn condition_after_intervention(
    model: &ComposedFinite,
    outcome: &str,
    interventions: &[(&str, &str)],
    observed: &[(&str, &str)],
    ctx: &ExecutionContext,
) -> Result<ConditionalDistribution, ObservationQueryError> {
    let law = intervened_law(model, interventions, observed, ctx)?;
    condition(&law, outcome, observed, ctx)
}

// ------------------------------------------------- continuous (Gaussian)

/// The Gaussian conditional law of one outcome given observed real values.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianConditional {
    /// The outcome variable.
    pub outcome: String,
    /// Conditional mean of the outcome.
    pub mean: f64,
    /// Conditional variance of the outcome.
    pub variance: f64,
    /// Log density of the observed values under their marginal law; `None`
    /// when nothing was observed.
    pub evidence_log_density: Option<f64>,
}

/// `P(outcome | do(interventions), observed values)` on a composed
/// linear-Gaussian model: the interventional joint Gaussian conditioned on the
/// observed real values by the Schur complement of the observed block.
///
/// An empty `interventions` is plain conditioning and an empty `observed` is
/// the interventional law; both may be empty. A recorded variable must not be
/// intervened on.
///
/// # Errors
/// An unknown variable, a repeated variable, the outcome among the observed or
/// intervened variables, a variable both observed and intervened on, a value
/// that is not finite or outside the domain a consumer was fitted on (for an
/// intervention), observed values of singular covariance, or cancellation.
pub fn condition_gaussian(
    model: &ComposedLinearGaussian,
    outcome: &str,
    interventions: &[(&str, f64)],
    observed: &[(&str, f64)],
    ctx: &ExecutionContext,
) -> Result<GaussianConditional, ObservationQueryError> {
    if ctx.cancellation.is_cancelled() {
        return Err(ObservationQueryError::Cancelled);
    }
    if !model.variables().iter().any(|v| v == outcome) {
        return Err(ObservationQueryError::UnknownVariable(outcome.to_owned()));
    }
    if observed.iter().chain(interventions).any(|&(v, _)| v == outcome) {
        return Err(ObservationQueryError::OutcomeObserved(outcome.to_owned()));
    }
    for &(variable, _) in observed {
        if !model.variables().iter().any(|v| v == variable) {
            return Err(ObservationQueryError::UnknownVariable(variable.to_owned()));
        }
        if interventions.iter().any(|&(i, _)| i == variable) {
            return Err(ObservationQueryError::ObservedAndIntervened(variable.to_owned()));
        }
    }
    let law = model.law(interventions).map_err(composition)?;
    let conditioned = law.condition(observed).map_err(|error| match error {
        GaussianConditioningError::UnknownVariable(name) => {
            ObservationQueryError::UnknownVariable(name)
        }
        GaussianConditioningError::RepeatedVariable(name) => {
            ObservationQueryError::RepeatedVariable(name)
        }
        GaussianConditioningError::NotFinite(_) => {
            ObservationQueryError::Invalid("an observed value must be finite")
        }
        GaussianConditioningError::SingularEvidence => ObservationQueryError::EvidenceSingular,
        GaussianConditioningError::Unrepresentable => {
            ObservationQueryError::Composition(CompositionError::Numerical {
                message: "the Gaussian conditional output is not representable as a finite number"
                    .into(),
            })
        }
    })?;
    let (Some(mean), Some(variance)) =
        (conditioned.mean_of(outcome), conditioned.variance_of(outcome))
    else {
        return Err(ObservationQueryError::UnknownVariable(outcome.to_owned()));
    };
    Ok(GaussianConditional {
        outcome: outcome.to_owned(),
        mean,
        variance: variance.max(0.0),
        evidence_log_density: (!observed.is_empty()).then(|| conditioned.evidence_log_density()),
    })
}

// ------------------------------------------------------- measured signals

/// The answer to conditioning on the recorded value of a construct's indicator.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredConditional {
    /// `P(recorded value, other observed values)` under the model.
    pub evidence_probability: f64,
    /// `(level, P(outcome = level | recorded value, other observed values))`.
    pub outcome: Vec<(String, f64)>,
    /// `(level, P(construct = level | recorded value, other observed values))`.
    pub construct_posterior: Vec<(String, f64)>,
}

/// Condition an outcome on the recorded value of an indicator of `construct`.
///
/// `likelihood[c]` is `P(recorded value | construct = level c)` for the
/// construct's levels in the model's level order. The indicator is taken to be
/// conditionally independent of the outcome and of every other observed
/// variable given the construct, so
/// `P(y | m, o) = sum_c P(y, c, o) L(m | c) / sum_{y, c} P(y, c, o) L(m | c)`.
/// The outcome may be the construct itself, which returns its posterior.
///
/// # Errors
/// An unknown variable or level, the construct also observed directly, the
/// outcome among the observed variables, a likelihood that is misaligned or
/// outside `[0, 1]`, evidence of probability zero, or cancellation.
pub fn condition_on_measured(
    law: &FiniteLaw,
    outcome: &str,
    construct: &str,
    observed: &[(&str, &str)],
    likelihood: &[f64],
    ctx: &ExecutionContext,
) -> Result<MeasuredConditional, ObservationQueryError> {
    let y = variable_index(law, outcome)?;
    let c = variable_index(law, construct)?;
    let fixed = resolve_assignments(law, observed)?;
    if fixed.iter().any(|&(v, _)| v == c) {
        return Err(ObservationQueryError::ConstructObserved(construct.to_owned()));
    }
    if fixed.iter().any(|&(v, _)| v == y) {
        return Err(ObservationQueryError::OutcomeObserved(outcome.to_owned()));
    }
    let width_c = law.levels()[c].len();
    if likelihood.len() != width_c
        || likelihood.iter().any(|l| !l.is_finite() || !(0.0..=1.0).contains(l))
    {
        return Err(ObservationQueryError::Invalid(
            "the indicator likelihood must hold one probability per construct level",
        ));
    }
    let mut posterior = vec![0.0_f64; width_c];
    let outcome_unnormalized: Vec<f64> = if y == c {
        let joint = bucketed(law, &[c], &fixed, ctx)?;
        for (ci, p) in joint.iter().enumerate() {
            posterior[ci] = p * likelihood[ci];
        }
        posterior.clone()
    } else {
        let width_y = law.levels()[y].len();
        let joint = bucketed(law, &[y, c], &fixed, ctx)?;
        let mut numerator = vec![0.0_f64; width_y];
        for (row, total) in joint.chunks(width_c).zip(numerator.iter_mut()) {
            for ((cell, &l), post) in row.iter().zip(likelihood).zip(posterior.iter_mut()) {
                let w = cell * l;
                *total += w;
                *post += w;
            }
        }
        numerator
    };
    let evidence: f64 = posterior.iter().sum();
    if evidence.is_nan() || evidence <= 0.0 {
        return Err(ObservationQueryError::ZeroProbabilityEvidence);
    }
    let outcome_probabilities: Vec<f64> =
        outcome_unnormalized.iter().map(|w| w / evidence).collect();
    let construct_probabilities: Vec<f64> = posterior.iter().map(|w| w / evidence).collect();
    Ok(MeasuredConditional {
        evidence_probability: evidence,
        outcome: named_levels(law, y, &outcome_probabilities),
        construct_posterior: named_levels(law, c, &construct_probabilities),
    })
}

// ----------------------------------------------------- threshold crossing

/// One observable level of a signal and what it does to the outcome.
#[derive(Clone, Debug, PartialEq)]
pub struct SignalLevelOutcome {
    /// The signal level.
    pub level: String,
    /// `P(signal = level | background)`.
    pub probability: f64,
    /// `P(outcome = outcome_level | signal = level, background)`.
    pub conditional: f64,
    /// Whether the conditional probability reaches the threshold.
    pub crosses: bool,
}

/// Which observations of a signal move an outcome probability across a level.
#[derive(Clone, Debug, PartialEq)]
pub struct ThresholdCrossing {
    /// The outcome level whose probability is tracked.
    pub outcome_level: String,
    /// The declared threshold.
    pub threshold: f64,
    /// Whether crossing means reaching it from below or from above.
    pub direction: Direction,
    /// Every signal level of positive probability, in level order.
    pub levels: Vec<SignalLevelOutcome>,
    /// Total probability of observing a crossing level.
    pub crossing_probability: f64,
}

/// The observed levels of `signal` under which `P(outcome = outcome_level)`
/// reaches `threshold` (at or above for [`Direction::Raise`], at or below for
/// [`Direction::Lower`]), and the probability of observing one.
///
/// `background` is recorded values held fixed throughout.
///
/// # Errors
/// An unknown variable or level, a repeated variable, the signal or outcome in
/// the background, a threshold outside `[0, 1]`, background of probability
/// zero, [`ObservationQueryError::LevelUnreachable`] (with the most extreme
/// conditional probability any observation attains) when no level of the
/// signal crosses, or cancellation.
#[allow(
    clippy::too_many_arguments,
    reason = "the query names the outcome, its level, the signal, the background, the threshold and its direction as separate declared scalars"
)]
pub fn threshold_crossing_observations(
    law: &FiniteLaw,
    outcome: &str,
    outcome_level: &str,
    signal: &str,
    background: &[(&str, &str)],
    threshold: f64,
    direction: Direction,
    ctx: &ExecutionContext,
) -> Result<ThresholdCrossing, ObservationQueryError> {
    check_closed_probability("the threshold must lie in [0, 1]", threshold)?;
    let y = variable_index(law, outcome)?;
    let s = variable_index(law, signal)?;
    if y == s {
        return Err(ObservationQueryError::OutcomeObserved(outcome.to_owned()));
    }
    let target = level_index(law, y, outcome_level)?;
    let fixed = resolve_assignments(law, background)?;
    if fixed.iter().any(|&(v, _)| v == y) {
        return Err(ObservationQueryError::OutcomeObserved(outcome.to_owned()));
    }
    if fixed.iter().any(|&(v, _)| v == s) {
        return Err(ObservationQueryError::RepeatedVariable(signal.to_owned()));
    }
    let width_y = law.levels()[y].len();
    let joint = bucketed(law, &[s, y], &fixed, ctx)?;
    let total: f64 = joint.iter().sum();
    if total.is_nan() || total <= 0.0 {
        return Err(ObservationQueryError::ZeroProbabilityEvidence);
    }
    let mut rows = Vec::new();
    let mut crossing_probability = 0.0;
    let mut extremum = match direction {
        Direction::Raise => f64::NEG_INFINITY,
        Direction::Lower => f64::INFINITY,
    };
    for (si, level) in law.levels()[s].iter().enumerate() {
        let mass: f64 = joint[si * width_y..(si + 1) * width_y].iter().sum();
        if mass <= 0.0 {
            continue;
        }
        let conditional = joint[si * width_y + target] / mass;
        let crosses = match direction {
            Direction::Raise => conditional >= threshold - LEVEL_TOLERANCE,
            Direction::Lower => conditional <= threshold + LEVEL_TOLERANCE,
        };
        extremum = match direction {
            Direction::Raise => extremum.max(conditional),
            Direction::Lower => extremum.min(conditional),
        };
        let probability = mass / total;
        if crosses {
            crossing_probability += probability;
        }
        rows.push(SignalLevelOutcome { level: level.clone(), probability, conditional, crosses });
    }
    if !rows.iter().any(|r| r.crosses) {
        return Err(ObservationQueryError::LevelUnreachable {
            level: threshold,
            extremum,
            direction,
            bound: UnreachableBound::NoObservationCrosses,
        });
    }
    Ok(ThresholdCrossing {
        outcome_level: outcome_level.to_owned(),
        threshold,
        direction,
        levels: rows,
        crossing_probability,
    })
}

// ------------------------------------------------------- finite Bayes model

/// A declared finite hypothesis space with a likelihood for each observation
/// level. Observations are conditionally independent given the hypothesis and
/// exchangeable, so the posterior depends on the multiset of observations and
/// not on their order.
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteBayesModel {
    hypotheses: Vec<String>,
    prior: Vec<f64>,
    observation_levels: Vec<String>,
    // likelihood[h * n_observation_levels + o] = P(observation = o | hypothesis = h)
    likelihood: Vec<f64>,
}

/// The posterior of a [`FiniteBayesModel`] after a set of observations.
#[derive(Clone, Debug, PartialEq)]
pub struct BayesPosterior {
    /// `(hypothesis, posterior probability)` in declaration order.
    pub hypotheses: Vec<(String, f64)>,
    /// Natural log of the probability of the observations under the model.
    pub log_evidence: f64,
    /// Probability of the observations under the model.
    pub evidence_probability: f64,
    /// `(observation level, posterior predictive probability of the next
    /// observation)`.
    pub predictive: Vec<(String, f64)>,
}

fn distinct_names(names: &[String], what: &'static str) -> Result<(), ObservationQueryError> {
    if names.is_empty() || names.iter().any(|n| n.trim().is_empty()) {
        return Err(ObservationQueryError::Invalid(what));
    }
    let set: BTreeSet<&String> = names.iter().collect();
    if set.len() != names.len() {
        return Err(ObservationQueryError::Invalid(what));
    }
    Ok(())
}

impl FiniteBayesModel {
    /// Declare a model. `likelihood` is row-major `[hypothesis][observation]`
    /// and every row is a distribution over the observation levels.
    ///
    /// # Errors
    /// Empty, blank or duplicate names, a bound exceeded, a prior or a
    /// likelihood row that is not a distribution within
    /// [`SIMPLEX_TOLERANCE`], or a shape mismatch.
    pub fn new(
        hypotheses: Vec<String>,
        prior: Vec<f64>,
        observation_levels: Vec<String>,
        likelihood: Vec<f64>,
    ) -> Result<Self, ObservationQueryError> {
        distinct_names(&hypotheses, "hypotheses must be distinct non-blank names")?;
        distinct_names(&observation_levels, "observation levels must be distinct non-blank names")?;
        admit_table(
            hypotheses.len().saturating_mul(observation_levels.len()),
            "the Bayes model table",
        )?;
        let h = hypotheses.len();
        let o = observation_levels.len();
        if prior.len() != h || likelihood.len() != h * o {
            return Err(ObservationQueryError::Invalid("prior or likelihood shape mismatch"));
        }
        let simplex = |values: &[f64]| {
            values.iter().all(|p| p.is_finite() && (0.0..=1.0).contains(p))
                && (values.iter().sum::<f64>() - 1.0).abs() <= SIMPLEX_TOLERANCE
        };
        if !simplex(&prior) {
            return Err(ObservationQueryError::Invalid("the prior is not a distribution"));
        }
        if likelihood.chunks(o).any(|row| !simplex(row)) {
            return Err(ObservationQueryError::Invalid(
                "a likelihood row is not a distribution over the observation levels",
            ));
        }
        Ok(Self { hypotheses, prior, observation_levels, likelihood })
    }

    /// Hypothesis names in declaration order.
    #[must_use]
    pub fn hypotheses(&self) -> &[String] {
        &self.hypotheses
    }

    /// Prior probabilities, aligned with [`Self::hypotheses`].
    #[must_use]
    pub fn prior(&self) -> &[f64] {
        &self.prior
    }

    /// Observation level names in declaration order.
    #[must_use]
    pub fn observation_levels(&self) -> &[String] {
        &self.observation_levels
    }

    /// Row-major `[hypothesis][observation]` likelihood.
    #[must_use]
    pub fn likelihood(&self) -> &[f64] {
        &self.likelihood
    }

    /// Refuse an update whose tally (`observations` items) plus table fold exceeds the budget.
    fn check_update_work(&self, observations: u64) -> Result<(), ObservationQueryError> {
        let cells =
            (self.hypotheses.len() as u64).saturating_mul(self.observation_levels.len() as u64);
        // Observations tallied plus likelihood-table cells folded, against the fit work limit.
        if observations.saturating_add(cells)
            > antecedent_core::numerical_admission::fit_work_limit()
        {
            return Err(ObservationQueryError::Invalid("the Bayes update exceeds its work budget"));
        }
        Ok(())
    }

    /// The posterior after `observations` (level names; any order).
    ///
    /// # Errors
    /// An unknown observation level, a tally plus table fold above
    /// the context's fit work limit, or observations of probability zero under
    /// every hypothesis.
    pub fn posterior(
        &self,
        observations: &[&str],
    ) -> Result<BayesPosterior, ObservationQueryError> {
        self.check_update_work(observations.len() as u64)?;
        let index: HashMap<&str, usize> = self
            .observation_levels
            .iter()
            .enumerate()
            .map(|(i, level)| (level.as_str(), i))
            .collect();
        let mut counts = vec![0_u64; self.observation_levels.len()];
        for level in observations {
            let Some(&i) = index.get(level) else {
                return Err(ObservationQueryError::UnknownLevel {
                    variable: "observation".to_owned(),
                    level: (*level).to_owned(),
                });
            };
            counts[i] += 1;
        }
        self.posterior_from_counts(&counts)
    }

    /// The posterior after observing level `i` exactly `counts[i]` times (the sufficient
    /// statistic of [`Self::posterior`]); the stream itself is never materialised, so the
    /// sequence length is bounded only by `u64` arithmetic.
    ///
    /// # Errors
    /// A count slice that does not match the observation levels, a table fold above
    /// the context's fit work limit, or observations of probability zero under every
    /// hypothesis.
    pub fn posterior_from_counts(
        &self,
        counts: &[u64],
    ) -> Result<BayesPosterior, ObservationQueryError> {
        let o = self.observation_levels.len();
        if counts.len() != o {
            return Err(ObservationQueryError::Invalid(
                "one count per observation level is required",
            ));
        }
        self.check_update_work(0)?;
        let log_weights: Vec<f64> = (0..self.hypotheses.len())
            .map(|h| {
                let mut w = self.prior[h].ln();
                for (i, &count) in counts.iter().enumerate() {
                    if count > 0 {
                        w += (count as f64) * self.likelihood[h * o + i].ln();
                    }
                }
                w
            })
            .collect();
        let max = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !max.is_finite() {
            return Err(ObservationQueryError::ZeroProbabilityEvidence);
        }
        let log_evidence = max + log_weights.iter().map(|w| (w - max).exp()).sum::<f64>().ln();
        let posterior: Vec<f64> = log_weights.iter().map(|w| (w - log_evidence).exp()).collect();
        let predictive = (0..o)
            .map(|i| {
                let p: f64 = (0..self.hypotheses.len())
                    .map(|h| posterior[h] * self.likelihood[h * o + i])
                    .sum();
                (self.observation_levels[i].clone(), p)
            })
            .collect();
        Ok(BayesPosterior {
            hypotheses: self.hypotheses.iter().cloned().zip(posterior).collect(),
            log_evidence,
            evidence_probability: log_evidence.exp(),
            predictive,
        })
    }
}

// ------------------------------------------------------------ conjugate model

/// A Beta prior on a Bernoulli success probability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BetaBernoulli {
    alpha: f64,
    beta: f64,
}

impl BetaBernoulli {
    /// Declare a prior `Beta(alpha, beta)`.
    ///
    /// # Errors
    /// A shape that is not finite and positive.
    pub fn new(alpha: f64, beta: f64) -> Result<Self, ObservationQueryError> {
        if alpha.is_finite() && beta.is_finite() && alpha > 0.0 && beta > 0.0 {
            Ok(Self { alpha, beta })
        } else {
            Err(ObservationQueryError::Invalid("Beta shapes must be finite and positive"))
        }
    }

    /// First shape.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Second shape.
    #[must_use]
    pub const fn beta(&self) -> f64 {
        self.beta
    }

    /// The mean, which is also the predictive probability of the next success.
    #[must_use]
    pub fn mean(&self) -> f64 {
        let total = self.alpha + self.beta;
        if total.is_finite() {
            return self.alpha / total;
        }
        // Both shapes are individually finite, while their sum can overflow
        // even though the ratio is well defined.
        let scale = self.alpha.max(self.beta);
        let alpha = self.alpha / scale;
        alpha / (alpha + self.beta / scale)
    }

    /// The posterior after `successes` and `failures` (conjugate update).
    ///
    /// # Errors
    /// A total count above `2^53`, where the update would not be exact.
    pub fn update(&self, successes: u64, failures: u64) -> Result<Self, ObservationQueryError> {
        const EXACT: u64 = 1 << 53;
        if successes.checked_add(failures).is_none_or(|count| count > EXACT) {
            return Err(ObservationQueryError::Invalid("observation counts exceed 2^53"));
        }
        let alpha = self.alpha + successes as f64;
        let beta = self.beta + failures as f64;
        if !alpha.is_finite() || !beta.is_finite() {
            return Err(ObservationQueryError::Invalid("updated Beta shapes must remain finite"));
        }
        Ok(Self { alpha, beta })
    }
}

// ---------------------------------------------------------- evidence needed

/// The likelihood ratio that moves a probability to a level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RequiredBayesFactor {
    /// The requested direction.
    pub direction: Direction,
    /// Smallest Bayes factor (posterior odds over prior odds) in that
    /// direction that reaches the level; `1.0` when no evidence is needed.
    pub factor: f64,
    /// The prior already satisfies the request.
    pub already_satisfied: bool,
}

fn satisfied_log_odds(direction: Direction, value: f64, target: f64) -> bool {
    match direction {
        Direction::Raise => value >= target - LEVEL_TOLERANCE,
        Direction::Lower => value <= target + LEVEL_TOLERANCE,
    }
}

/// The exact Bayes factor that moves a probability from `prior` to `level`:
/// `[level / (1 - level)] / [prior / (1 - prior)]`.
///
/// # Errors
/// A prior or level outside `(0, 1)`.
pub fn required_bayes_factor(
    prior: f64,
    level: f64,
    direction: Direction,
) -> Result<RequiredBayesFactor, ObservationQueryError> {
    check_open_probability("the prior must lie in (0, 1)", prior)?;
    check_open_probability("the level must lie in (0, 1)", level)?;
    let (start, target) = (log_odds(prior), log_odds(level));
    if satisfied_log_odds(direction, start, target) {
        return Ok(RequiredBayesFactor { direction, factor: 1.0, already_satisfied: true });
    }
    Ok(RequiredBayesFactor { direction, factor: (target - start).exp(), already_satisfied: false })
}

/// The smallest number of identical observations that reaches a level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvidenceRequirement {
    /// The requested direction.
    pub direction: Direction,
    /// Smallest observation count that reaches the level.
    pub observations: u64,
    /// The probability after that many observations.
    pub value_at_requirement: f64,
    /// The starting probability already satisfies the request (zero
    /// observations).
    pub already_satisfied: bool,
    /// Bayes factor of one observation in the requested direction, where the
    /// route is a likelihood-ratio route.
    pub bayes_factor_per_observation: Option<f64>,
}

/// Smallest number `n` of consecutive conditionally independent binary-signal
/// observations of one kind that moves `P(H)` from `prior` to `level`.
///
/// Raising uses positive readings (Bayes factor `rate_given_hypothesis /
/// rate_given_complement`); lowering uses negative readings
/// (`(1 - rate_given_hypothesis) / (1 - rate_given_complement)`). A level that
/// the signal cannot reach, or reaches only beyond `max_observations`, is
/// [`ObservationQueryError::LevelUnreachable`] carrying the most extreme
/// probability reachable.
///
/// # Errors
/// A probability outside its range, `max_observations` of zero or above
/// the fit work limit, or an unreachable level.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the solve converts a nonnegative integer-valued float already compared against max_observations"
)]
pub fn observations_required_binary_signal(
    prior: f64,
    level: f64,
    direction: Direction,
    rate_given_hypothesis: f64,
    rate_given_complement: f64,
    max_observations: u64,
) -> Result<EvidenceRequirement, ObservationQueryError> {
    check_open_probability("the prior must lie in (0, 1)", prior)?;
    check_open_probability("the level must lie in (0, 1)", level)?;
    check_closed_probability("rate_given_hypothesis must lie in [0, 1]", rate_given_hypothesis)?;
    check_closed_probability("rate_given_complement must lie in [0, 1]", rate_given_complement)?;
    if max_observations == 0
        || max_observations > antecedent_core::numerical_admission::fit_work_limit()
    {
        return Err(ObservationQueryError::Invalid("max_observations is outside its bound"));
    }
    let (start, target) = (log_odds(prior), log_odds(level));
    if satisfied_log_odds(direction, start, target) {
        return Ok(EvidenceRequirement {
            direction,
            observations: 0,
            value_at_requirement: prior,
            already_satisfied: true,
            bayes_factor_per_observation: None,
        });
    }
    let (numerator, denominator) = match direction {
        Direction::Raise => (rate_given_hypothesis, rate_given_complement),
        Direction::Lower => (1.0 - rate_given_hypothesis, 1.0 - rate_given_complement),
    };
    let unreachable = |extremum: f64, bound: UnreachableBound| {
        Err(ObservationQueryError::LevelUnreachable { level, extremum, direction, bound })
    };
    // Log Bayes factor of one observation of the moving kind.
    let log_bf = if numerator <= 0.0 && denominator <= 0.0 {
        return unreachable(prior, UnreachableBound::SignalDoesNotMove);
    } else if denominator <= 0.0 {
        f64::INFINITY
    } else if numerator <= 0.0 {
        f64::NEG_INFINITY
    } else {
        numerator.ln() - denominator.ln()
    };
    let moves = match direction {
        Direction::Raise => log_bf > 0.0,
        Direction::Lower => log_bf < 0.0,
    };
    if !moves {
        return unreachable(prior, UnreachableBound::SignalDoesNotMove);
    }
    let bayes_factor_per_observation = Some(log_bf.exp());
    if log_bf.is_infinite() {
        // One observation settles the hypothesis: the posterior is 0 or 1.
        let settled = if matches!(direction, Direction::Raise) { 1.0 } else { 0.0 };
        return Ok(EvidenceRequirement {
            direction,
            observations: 1,
            value_at_requirement: settled,
            already_satisfied: false,
            bayes_factor_per_observation,
        });
    }
    let at = |n: u64| start + (n as f64) * log_bf;
    let estimate = ((target - start) / log_bf).ceil();
    let budget = max_observations as f64;
    if !estimate.is_finite() || estimate > budget + 1.0 {
        return unreachable(
            from_log_odds(at(max_observations)),
            UnreachableBound::ObservationBudget { max_observations },
        );
    }
    let mut n = estimate.max(0.0) as u64;
    while n > 0 && satisfied_log_odds(direction, at(n - 1), target) {
        n -= 1;
    }
    while !satisfied_log_odds(direction, at(n), target) {
        n += 1;
        if n > max_observations {
            return unreachable(
                from_log_odds(at(max_observations)),
                UnreachableBound::ObservationBudget { max_observations },
            );
        }
    }
    if n > max_observations {
        return unreachable(
            from_log_odds(at(max_observations)),
            UnreachableBound::ObservationBudget { max_observations },
        );
    }
    Ok(EvidenceRequirement {
        direction,
        observations: n,
        value_at_requirement: from_log_odds(at(n)),
        already_satisfied: false,
        bayes_factor_per_observation,
    })
}

/// Smallest number of consecutive successes (raising) or failures (lowering)
/// that moves a Beta-Bernoulli predictive probability to `level`.
///
/// After `n` successes the predictive probability is `(a + n) / (a + b + n)`;
/// after `n` failures it is `a / (a + b + n)`.
///
/// # Errors
/// A level outside `(0, 1)`, `max_observations` outside its bound, or a level
/// reachable only beyond `max_observations` (with the predictive probability
/// at the bound as the most extreme reachable value).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the solve converts a nonnegative integer-valued float already compared against max_observations"
)]
pub fn observations_required_conjugate(
    prior: &BetaBernoulli,
    level: f64,
    direction: Direction,
    max_observations: u64,
) -> Result<EvidenceRequirement, ObservationQueryError> {
    check_open_probability("the level must lie in (0, 1)", level)?;
    if max_observations == 0
        || max_observations > antecedent_core::numerical_admission::fit_work_limit()
    {
        return Err(ObservationQueryError::Invalid("max_observations is outside its bound"));
    }
    let (a, b) = (prior.alpha, prior.beta);
    let value_after = |n: u64| -> f64 {
        let n = n as f64;
        let total = a + b + n;
        if total.is_finite() {
            return match direction {
                Direction::Raise => (a + n) / total,
                Direction::Lower => a / total,
            };
        }
        // Scaling avoids overflow for valid finite shapes near f64::MAX.
        let scale = a.max(b).max(n);
        let (a, b, n) = (a / scale, b / scale, n / scale);
        match direction {
            Direction::Raise => (a + n) / (a + b + n),
            Direction::Lower => a / (a + b + n),
        }
    };
    let satisfied = |p: f64| match direction {
        Direction::Raise => p >= level - LEVEL_TOLERANCE,
        Direction::Lower => p <= level + LEVEL_TOLERANCE,
    };
    if satisfied(prior.mean()) {
        return Ok(EvidenceRequirement {
            direction,
            observations: 0,
            value_at_requirement: prior.mean(),
            already_satisfied: true,
            bayes_factor_per_observation: None,
        });
    }
    let budget_exceeded = || {
        Err(ObservationQueryError::LevelUnreachable {
            level,
            extremum: value_after(max_observations),
            direction,
            bound: UnreachableBound::ObservationBudget { max_observations },
        })
    };
    if !satisfied(value_after(max_observations)) {
        return budget_exceeded();
    }
    // The predictive probability is monotone in n. Binary search the bounded
    // integer domain instead of using a closed form whose intermediate sums
    // can overflow for otherwise valid Beta shapes.
    let mut low = 0_u64;
    let mut high = max_observations;
    while low < high {
        let mid = low + (high - low) / 2;
        if satisfied(value_after(mid)) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    let n = low;
    Ok(EvidenceRequirement {
        direction,
        observations: n,
        value_at_requirement: value_after(n),
        already_satisfied: false,
        bayes_factor_per_observation: None,
    })
}

// ------------------------------------------- aggregate and interval evidence on a joint law

use std::collections::BTreeMap;

use antecedent_core::{CanonicalWriter, CausalRng, SemanticDigest, mix64};
use antecedent_stats::result_law::{
    AlignmentKey, DrawsLaw, GaussianLaw, LawDeclaration, NormalityBasis, ResultLaw, ResultLawError,
};

use crate::aggregate::{AggregateOperator, RowKind, RowSpec};
use crate::compose::JointGaussian;
use crate::compose::gaussian_linear::{
    AdmissionRefusal, EvidenceEstimate, LinearConditioningError, WeightedDraws,
    condition_draws_on_intervals, condition_draws_on_values, condition_gaussian_linear,
};

const TAG_VALUE_LINEAGE: &str = "antecedent.model.observation_query.aggregate_values.v1";
const TAG_INTERVAL_LINEAGE: &str = "antecedent.model.observation_query.aggregate_intervals.v1";
const TAG_DRAW_RUN: &str = "antecedent.model.observation_query.conditioning_draws.v1";
const TAG_DRAW_LAYOUT: &str = "antecedent.model.observation_query.conditioning_layout.v1";

/// A linear aggregate of named variables: `sum_j weight_j * variable_j`.
#[derive(Clone, Debug, PartialEq)]
pub struct AggregateRow {
    /// The name of the aggregate, unique among the evidence of one query.
    pub name: String,
    /// The `(variable, weight)` terms.
    pub terms: Vec<(String, f64)>,
}

/// Evidence on one aggregate of a continuous joint law.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum AggregateConstraint {
    /// The aggregate was recorded at `value`; `noise_variance` is the variance of the recording
    /// error, `None` for an exact recording.
    Value {
        /// The aggregate.
        row: AggregateRow,
        /// The recorded value.
        value: f64,
        /// The variance of the recording error.
        noise_variance: Option<f64>,
    },
    /// The aggregate lies in `[lower, upper]`; a bound may be infinite.
    Interval {
        /// The aggregate.
        row: AggregateRow,
        /// The lower bound.
        lower: f64,
        /// The upper bound.
        upper: f64,
    },
}

/// The draws a sampled conditional law is made from. Neither the count nor the seed enters the
/// identity of the law they produce, only the identity of the draw set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConditioningDraws {
    /// Number of draws taken from the law before the evidence is applied.
    pub draws: usize,
    /// Seed of the draw stream.
    pub seed: u64,
}

/// Why a joint law could not be conditioned on aggregate evidence.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum AggregateConditioningError {
    /// An aggregate names a variable the law does not have.
    #[error("unknown variable `{0}`")]
    UnknownVariable(String),
    /// Two pieces of evidence share a name.
    #[error("evidence `{0}` is declared more than once")]
    RepeatedEvidence(String),
    /// An aggregate is empty, repeats a variable or does not fit the law.
    #[error("aggregate `{aggregate}`: {reason}")]
    InvalidAggregate {
        /// The aggregate.
        aggregate: String,
        /// What is wrong with it.
        reason: String,
    },
    /// Evidence that is applied to draws was stated without a draw count and a seed.
    #[error("this evidence is applied to draws: state a draw count above zero and a seed")]
    DrawsRequired,
    /// The law's form does not declare the operation the evidence needs. Nothing is
    /// approximated in its place.
    #[error("a {form} law does not declare {operation}")]
    NotDeclared {
        /// The form of the law.
        form: &'static str,
        /// The operation that was needed.
        operation: &'static str,
    },
    /// A refusal of the conditioning kernels.
    #[error(transparent)]
    Conditioning(#[from] LinearConditioningError),
    /// A refusal of the law types.
    #[error(transparent)]
    Law(#[from] ResultLawError),
    /// The aggregate operator refused its declaration.
    #[error("aggregate operator: {0}")]
    Operator(String),
    /// Cancellation was observed at a work boundary.
    #[error("observation query cancelled")]
    Cancelled,
}

/// What the exact step of a conditional law reports.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExactConditioning {
    /// Rank of the evidence covariance: the number of independent functionals the values held.
    pub rank: usize,
    /// Log density of the evidence on the range of its covariance.
    pub log_evidence_density: f64,
}

/// What the sampled step of a conditional law reports. Every number is an estimate from draws.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledConditioning {
    /// The Kish effective sample size of the weighted draws.
    pub effective_sample_size: f64,
    /// What the last evidence weight estimates, with its error.
    pub evidence: EvidenceEstimate,
    /// Weighted mean of every variable, in the law's variable order.
    pub means: Vec<f64>,
    /// Self-normalised Monte Carlo standard error of every mean.
    pub standard_errors: Vec<f64>,
}

/// The conditional joint law of every variable, with its own identity.
///
/// A Gaussian law conditioned on exact or noisy aggregate values is again a Gaussian law on the
/// base law's normality basis. A law conditioned on an interval, or a sampled law conditioned on
/// anything, is the draws carrying importance weights; every statement taken from it is an
/// empirical statement with its Monte Carlo error, and it declares no CDF, quantile or density.
#[derive(Clone, Debug, PartialEq)]
pub struct ConditionalJointLaw {
    variables: Vec<String>,
    law: ResultLaw,
    declaration: LawDeclaration,
    identity: SemanticDigest,
    base_identity: SemanticDigest,
    exact: Option<ExactConditioning>,
    sampled: Option<SampledConditioning>,
}

impl ConditionalJointLaw {
    /// The variables, in the law's coordinate order.
    #[must_use]
    pub fn variables(&self) -> &[String] {
        &self.variables
    }

    /// The conditional law.
    #[must_use]
    pub const fn law(&self) -> &ResultLaw {
        &self.law
    }

    /// The conditional law, consumed.
    #[must_use]
    pub fn into_law(self) -> ResultLaw {
        self.law
    }

    /// The declaration the identity is read from.
    #[must_use]
    pub const fn declaration(&self) -> &LawDeclaration {
        &self.declaration
    }

    /// The identity of the conditional law: derived from the base law's identity and the
    /// evidence (the operator, the values or bounds and the noise), never from a draw count or a
    /// seed.
    #[must_use]
    pub const fn identity(&self) -> SemanticDigest {
        self.identity
    }

    /// The identity of the law that was conditioned.
    #[must_use]
    pub const fn base_identity(&self) -> SemanticDigest {
        self.base_identity
    }

    /// The exact step, when the evidence held values a Gaussian law was conditioned on.
    #[must_use]
    pub const fn exact(&self) -> Option<&ExactConditioning> {
        self.exact.as_ref()
    }

    /// The sampled step, when the law is a weighted draw set.
    #[must_use]
    pub const fn sampled(&self) -> Option<&SampledConditioning> {
        self.sampled.as_ref()
    }
}

/// One resolved row of evidence: its name and its `(coordinate, weight)` terms.
struct EvidenceRow {
    name: String,
    terms: Vec<(usize, f64)>,
}

fn operator_error(error: &crate::error::ModelError) -> AggregateConditioningError {
    AggregateConditioningError::Operator(error.to_string())
}

fn variable_positions(variables: &[String]) -> BTreeMap<&str, usize> {
    variables.iter().enumerate().map(|(i, v)| (v.as_str(), i)).collect()
}

fn resolve_row(
    row: &AggregateRow,
    index: &BTreeMap<&str, usize>,
) -> Result<EvidenceRow, AggregateConditioningError> {
    if row.terms.is_empty() {
        return Err(AggregateConditioningError::InvalidAggregate {
            aggregate: row.name.clone(),
            reason: "an aggregate combines at least one variable".into(),
        });
    }
    let mut terms = Vec::with_capacity(row.terms.len());
    for (variable, weight) in &row.terms {
        let Some(&column) = index.get(variable.as_str()) else {
            return Err(AggregateConditioningError::UnknownVariable(variable.clone()));
        };
        if terms.iter().any(|&(c, _)| c == column) {
            return Err(AggregateConditioningError::InvalidAggregate {
                aggregate: row.name.clone(),
                reason: format!("variable `{variable}` appears twice"),
            });
        }
        terms.push((column, *weight));
    }
    Ok(EvidenceRow { name: row.name.clone(), terms })
}

/// The operator whose rows are `rows`, in the order given. A row of weights all exactly one is a
/// sum, one of weights all `1 / len` a mean, any other a weighted row.
fn operator_of(
    rows: &[&EvidenceRow],
    coordinates: usize,
) -> Result<AggregateOperator, AggregateConditioningError> {
    let specs: Vec<RowSpec> = rows
        .iter()
        .map(|row| {
            let mean_weight = 1.0 / row.terms.len() as f64;
            let kind = if row.terms.iter().all(|&(_, w)| w.to_bits() == 1.0_f64.to_bits()) {
                RowKind::Flow
            } else if row.terms.iter().all(|&(_, w)| w.to_bits() == mean_weight.to_bits()) {
                RowKind::Mean
            } else {
                RowKind::Weighted
            };
            RowSpec::new(row.name.clone(), kind, row.terms.clone())
        })
        .collect();
    AggregateOperator::from_rows(coordinates, specs).map_err(|error| operator_error(&error))
}

fn cancelled_or(error: LinearConditioningError) -> AggregateConditioningError {
    if matches!(error, LinearConditioningError::Admission(AdmissionRefusal::Cancelled)) {
        AggregateConditioningError::Cancelled
    } else {
        AggregateConditioningError::Conditioning(error)
    }
}

fn law_failure(error: ResultLawError) -> AggregateConditioningError {
    if matches!(error, ResultLawError::Cancelled) {
        AggregateConditioningError::Cancelled
    } else {
        AggregateConditioningError::Law(error)
    }
}

/// One evidence row in aggregate conditioning: an exact value or an interval.
enum Evidence {
    Value(EvidenceRow, f64, Option<f64>),
    Interval(EvidenceRow, f64, f64),
}

/// Condition the joint law `base` of `variables` on single-variable values, aggregate values and
/// intervals.
///
/// * A Gaussian law conditioned on values (`exact_values` are exact recordings of single
///   variables, an aggregate value may carry noise) is exact: the result is a Gaussian law on the
///   base law's normality basis, with the identity the conditioning kernel derives from the base
///   identity and the evidence.
/// * Interval evidence, or a draw set as the base, is applied to draws by importance weights. A
///   Gaussian base needs `sampling` (the draws are taken from the exact conditional of the
///   values, when there are any). The result is the draws carrying the weights, under the
///   alignment key the kernel derives, with the weighted mean and Monte Carlo standard error of
///   every variable. Its identity is derived from the base identity and the evidence and does not
///   read the draw count or the seed.
/// * Exact values on a draw set have probability zero and are refused; so is any base form that
///   declares neither linear conditioning nor sampling. Nothing is approximated.
///
/// The rows are applied in the order of their names, so the order the evidence was listed in
/// changes neither the result nor the identity.
///
/// # Errors
/// An unknown variable, a repeated name, an invalid aggregate, interval evidence without draws,
/// a base form that does not declare the operation, any refusal of the conditioning kernels
/// (impossible evidence, no draw satisfying the evidence, inadmissible work or memory), or
/// cancellation.
#[allow(
    clippy::too_many_lines,
    reason = "one pass: resolve the evidence, condition exactly, then weight the draws, deriving the identity at each step"
)]
pub fn condition_law_on_aggregates(
    base: &ResultLaw,
    declaration: &LawDeclaration,
    variables: &[String],
    exact_values: &[(String, f64)],
    aggregates: &[AggregateConstraint],
    sampling: Option<ConditioningDraws>,
    ctx: &ExecutionContext,
) -> Result<ConditionalJointLaw, AggregateConditioningError> {
    if ctx.cancellation.is_cancelled() {
        return Err(AggregateConditioningError::Cancelled);
    }
    let n = variables.len();
    if base.dimension() != n {
        return Err(AggregateConditioningError::InvalidAggregate {
            aggregate: String::new(),
            reason: format!("the law has {} coordinates for {n} variables", base.dimension()),
        });
    }
    let index = variable_positions(variables);

    // Every evidence row, single-variable exact values first, then aggregates. Names are the
    // address of a row, so evidence is ordered by name and a repeated name is refused.
    let name_of = |evidence: &Evidence| match evidence {
        Evidence::Value(row, ..) | Evidence::Interval(row, ..) => row.name.clone(),
    };
    let mut evidence: Vec<Evidence> = Vec::new();
    for (variable, value) in exact_values {
        let row = resolve_row(
            &AggregateRow { name: variable.clone(), terms: vec![(variable.clone(), 1.0)] },
            &index,
        )?;
        evidence.push(Evidence::Value(row, *value, None));
    }
    for constraint in aggregates {
        match constraint {
            AggregateConstraint::Value { row, value, noise_variance } => {
                evidence.push(Evidence::Value(resolve_row(row, &index)?, *value, *noise_variance));
            }
            AggregateConstraint::Interval { row, lower, upper } => {
                evidence.push(Evidence::Interval(resolve_row(row, &index)?, *lower, *upper));
            }
        }
    }
    let names: Vec<String> = evidence.iter().map(name_of).collect();
    let evidence =
        antecedent_core::canonical_order::by_unique_key(evidence, name_of).map_err(|_| {
            // The first name already seen earlier in the listing.
            let repeated = names.iter().enumerate().find(|&(at, name)| names[..at].contains(name));
            AggregateConditioningError::RepeatedEvidence(
                repeated.map_or_else(String::new, |(_, name)| name.clone()),
            )
        })?;
    let mut value_rows: Vec<(EvidenceRow, f64, Option<f64>)> = Vec::new();
    let mut interval_rows: Vec<(EvidenceRow, f64, f64)> = Vec::new();
    for item in evidence {
        match item {
            Evidence::Value(row, value, noise) => value_rows.push((row, value, noise)),
            Evidence::Interval(row, lower, upper) => interval_rows.push((row, lower, upper)),
        }
    }
    let value_operands: Vec<&EvidenceRow> = value_rows.iter().map(|(row, _, _)| row).collect();
    let interval_operands: Vec<&EvidenceRow> =
        interval_rows.iter().map(|(row, _, _)| row).collect();
    let values: Vec<f64> = value_rows.iter().map(|(_, value, _)| *value).collect();
    let noise: Vec<f64> = value_rows.iter().map(|(_, _, noise)| noise.unwrap_or(0.0)).collect();
    let any_noise = value_rows.iter().any(|(_, _, noise)| noise.is_some());

    let base_identity = base.law_identity(declaration);
    let mut law = base.clone();
    let mut declaration = declaration.clone();
    let mut identity = base_identity;
    let mut exact = None;
    let mut exact_done = value_rows.is_empty();

    // Exact conditioning of a Gaussian law on the values.
    if !value_rows.is_empty() && matches!(law, ResultLaw::Gaussian(_)) {
        let operator = operator_of(&value_operands, n)?;
        let conditioned = condition_gaussian_linear(
            &law,
            &declaration,
            &operator,
            &values,
            any_noise.then_some(noise.as_slice()),
            ctx,
        )
        .map_err(cancelled_or)?;
        exact = Some(ExactConditioning {
            rank: conditioned.rank(),
            log_evidence_density: conditioned.log_evidence_density(),
        });
        declaration = conditioned.declaration().clone();
        law = conditioned.into_law();
        identity = law.law_identity(&declaration);
        exact_done = true;
    }

    if interval_rows.is_empty() && exact_done {
        return Ok(ConditionalJointLaw {
            variables: variables.to_vec(),
            law,
            declaration,
            identity,
            base_identity,
            exact,
            sampled: None,
        });
    }

    // Everything else is applied to draws.
    let mut draws: DrawsLaw = match &law {
        ResultLaw::Gaussian(gaussian) => {
            let Some(sampling) = sampling.filter(|s| s.draws > 0) else {
                return Err(AggregateConditioningError::DrawsRequired);
            };
            let mut rng = CausalRng::from_seed(mix64(sampling.seed));
            let mut run = CanonicalWriter::new(TAG_DRAW_RUN);
            run.bytes(identity.as_bytes())
                .word(sampling.seed)
                .word(u64::try_from(sampling.draws).unwrap_or(u64::MAX));
            let layout = CanonicalWriter::new(TAG_DRAW_LAYOUT).finish();
            gaussian.sample(sampling.draws, &mut rng, ctx).map_err(law_failure)?.with_alignment(
                AlignmentKey::DrawIndex {
                    run: SemanticDigest::from_bytes(run.finish()),
                    chain_layout: SemanticDigest::from_bytes(layout),
                },
            )
        }
        ResultLaw::Draws(stored) => stored.clone(),
        other => {
            return Err(AggregateConditioningError::NotDeclared {
                form: other.form().name(),
                operation: "conditioning on a linear functional",
            });
        }
    };
    let targets = AggregateOperator::empty(n)
        .and_then(|empty| empty.with_identity(variables))
        .map_err(|error| operator_error(&error))?;
    let mut last: Option<WeightedDraws> = None;
    let mut chain_identity = identity;
    let mut chain_declaration = declaration;

    if !interval_rows.is_empty() {
        let operator = operator_of(&interval_operands, n)?;
        let bounds: Vec<(f64, f64)> =
            interval_rows.iter().map(|(_, lower, upper)| (*lower, *upper)).collect();
        let flat: Vec<f64> = bounds.iter().flat_map(|&(lower, upper)| [lower, upper]).collect();
        let weighted = condition_draws_on_intervals(&draws, &operator, &bounds, &targets, ctx)
            .map_err(cancelled_or)?;
        let mut lineage = CanonicalWriter::new(TAG_INTERVAL_LINEAGE);
        lineage.bytes(operator.identity().as_bytes()).reals(&flat);
        chain_declaration = LawDeclaration::derived(
            (&chain_declaration, &chain_identity),
            &[],
            &SemanticDigest::from_bytes(lineage.finish()),
            &[],
        );
        draws = weighted.law().clone();
        chain_identity = draws.law_identity(&chain_declaration);
        last = Some(weighted);
    }
    if !exact_done {
        let operator = operator_of(&value_operands, n)?;
        let weighted = condition_draws_on_values(&draws, &operator, &values, &noise, &targets, ctx)
            .map_err(cancelled_or)?;
        let mut lineage = CanonicalWriter::new(TAG_VALUE_LINEAGE);
        lineage.bytes(operator.identity().as_bytes()).reals(&values).reals(&noise);
        chain_declaration = LawDeclaration::derived(
            (&chain_declaration, &chain_identity),
            &[],
            &SemanticDigest::from_bytes(lineage.finish()),
            &[],
        );
        draws = weighted.law().clone();
        chain_identity = draws.law_identity(&chain_declaration);
        last = Some(weighted);
    }
    let Some(weighted) = last else {
        return Err(AggregateConditioningError::DrawsRequired);
    };
    let sampled = SampledConditioning {
        effective_sample_size: weighted.effective_sample_size(),
        evidence: weighted.evidence(),
        means: weighted.means().to_vec(),
        standard_errors: weighted.standard_errors().to_vec(),
    };
    Ok(ConditionalJointLaw {
        variables: variables.to_vec(),
        law: ResultLaw::Draws(draws),
        declaration: chain_declaration,
        identity: chain_identity,
        base_identity,
        exact,
        sampled: Some(sampled),
    })
}

/// Condition the joint Gaussian law of a composed linear-Gaussian model (possibly under
/// `do(...)`) on aggregate evidence; see [`condition_law_on_aggregates`]. The law keeps the
/// declared-model normality basis.
///
/// # Errors
/// As [`condition_law_on_aggregates`]; a covariance the Gaussian law refuses.
pub fn condition_joint_on_aggregates(
    joint: &JointGaussian,
    declaration: &LawDeclaration,
    exact_values: &[(String, f64)],
    aggregates: &[AggregateConstraint],
    sampling: Option<ConditioningDraws>,
    ctx: &ExecutionContext,
) -> Result<ConditionalJointLaw, AggregateConditioningError> {
    let gaussian = GaussianLaw::new(
        joint.mean().to_vec(),
        joint.covariance_matrix(),
        NormalityBasis::DeclaredModelLaw,
    )
    .map_err(law_failure)?;
    condition_law_on_aggregates(
        &ResultLaw::Gaussian(gaussian),
        declaration,
        joint.variables(),
        exact_values,
        aggregates,
        sampling,
        ctx,
    )
}
