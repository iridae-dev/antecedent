//! Finite-action inverse-outcome query over a supported forward response.
//!
//! The question is "which of these enumerated interventions reach a target
//! mean?": `E[Y^do(a)] >= threshold` (or `<=`) for a caller-supplied finite
//! action grid, each action with a declared cost and named constraints. The
//! module owns no estimator. The forward response `a -> E[Y^do(a)]` is
//! evaluated by an existing, supported response route and handed in as a
//! [`ForwardEvaluation`]; this module classifies every enumerated action
//! against it and refuses what it cannot answer:
//!
//! - an action off the evaluated grid is `unevaluated`, never interpolated;
//! - an action the forward route reports outside empirical support (or whose
//!   support evidence is missing) is `unsupported`;
//! - an action that violates a declared constraint or budget is `infeasible`;
//! - the remaining actions are `feasible` or `infeasible` by their point
//!   estimate against the threshold, within a declared numerical tolerance.
//!
//! Classification is point-based. When the forward route carries a pointwise
//! or simultaneous interval, the report additionally flags an action
//! `robustly_feasible` when that interval, used exactly as published, lies on
//! the feasible side of the threshold. That flag adds no coverage claim: it is
//! not a joint statement over the action grid for a pointwise band, and it
//! does not account for the selection of an action by its estimate.
//!
//! "Feasible", "infeasible", "necessary" and "sufficient" are relative to the
//! enumerated action set and the forward response's declared assumptions;
//! an action that was not enumerated is unresolved, never excluded. A mean
//! threshold is not a chance constraint `P(Y^do(a) >= y) >= q`, a quantile
//! target needs the interventional distribution, and an observational
//! `P(X | Y)` is not an action: all three are typed refusals.
//!
//! The report carries an order-invariant identity digest of every input and
//! is a pure function of them, so an independent consumer recomputes it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use antecedent_core::{
    CancellationToken, CanonicalWriter, IntervalInterpretation, SupportStatus, reason_code,
};

use crate::analysis::supplied_terminal::{
    Reading, TerminalError, TerminalSpec, admit_compile, compiled_terminal, lower,
};
use crate::planner::lowered::{Composition, EvidenceRole, FunctionalKind, ProgramCell};

/// What a result is and is not, carried on every report.
pub const INVERSE_SCOPE_NOTE: &str = "Classification is relative to the enumerated action set and the forward response's declared assumptions; an action that was not enumerated is unresolved, not excluded. Feasibility is point-based; a robustly-feasible flag uses the forward route's own interval as published and adds no coverage claim.";

/// A refusal of an inverse-outcome query, with its registered reason code.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{detail}: {message}")]
pub struct InverseOutcomeError {
    /// Registered runtime-refusal reason code.
    pub code: &'static str,
    /// Stable `inverse.*` detail.
    pub detail: &'static str,
    /// Human-readable explanation.
    pub message: String,
}

fn invalid(detail: &'static str, message: impl Into<String>) -> InverseOutcomeError {
    InverseOutcomeError { code: reason_code!("invalid_argument"), detail, message: message.into() }
}

fn functional_unsupported(detail: &'static str, message: impl Into<String>) -> InverseOutcomeError {
    InverseOutcomeError {
        code: reason_code!("inverse_functional_unsupported"),
        detail,
        message: message.into(),
    }
}

fn route_not_supported_err(
    detail: &'static str,
    message: impl Into<String>,
) -> InverseOutcomeError {
    InverseOutcomeError {
        code: reason_code!("route_not_supported"),
        detail,
        message: message.into(),
    }
}

super::string_enum! {
    /// Which side of the threshold is the goal.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum TargetDirection, lookup = parse {
        /// `E[Y^do(a)] >= threshold`.
        AtLeast => "at_least",
        /// `E[Y^do(a)] <= threshold`.
        AtMost => "at_most",
    }
}

/// The question asked. Only the target-mean query executes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InverseQuery {
    /// A threshold on the interventional mean.
    TargetMean {
        /// Threshold on `E[Y^do(a)]`.
        threshold: f64,
        /// Which side of the threshold is the goal.
        direction: TargetDirection,
    },
    /// `P(Y^do(a) >= threshold) >= probability`: refused.
    ChanceConstraint {
        /// Outcome threshold.
        threshold: f64,
        /// Required probability.
        probability: f64,
    },
    /// A target quantile of `Y^do(a)`: refused.
    Quantile {
        /// Quantile level.
        level: f64,
        /// Outcome threshold on that quantile.
        threshold: f64,
    },
    /// Observational scenarios compatible with an outcome: refused.
    ObservationalScenarios,
}

super::string_enum! {
    /// Whether the forward evaluation carries per-point or one surface-wide support label.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SupportBasis, lookup = parse {
        /// One label per evaluated point (a temporal dose-by-horizon surface).
        PerPoint => "per_point",
        /// The worst label over the whole surface, copied to every point (a static curve).
        SurfaceWorstCase => "surface_worst_case",
    }
}

super::string_enum! {
    /// Coverage scope of the forward interval.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum IntervalScope, lookup = parse {
        /// One interval per grid point, no joint coverage.
        Pointwise => "pointwise",
        /// One band calibrated over the whole evaluated grid.
        Simultaneous => "simultaneous",
    }
}

/// An interval published by the forward route, row-aligned with its points.
#[derive(Clone, Debug, PartialEq)]
pub struct ForwardInterval {
    /// Pointwise or simultaneous.
    pub scope: IntervalScope,
    /// Confidence or credible.
    pub interpretation: IntervalInterpretation,
    /// The forward route's own level.
    pub level: f64,
    /// Lower endpoint per evaluated point.
    pub lower: Vec<f64>,
    /// Upper endpoint per evaluated point.
    pub upper: Vec<f64>,
}

/// The forward response `a -> E[Y^do(a)]` as the supported route evaluated it.
#[derive(Clone, Debug, PartialEq)]
pub struct ForwardEvaluation {
    /// Outcome name.
    pub outcome: String,
    /// Declared population label (the forward route's target population).
    pub population: String,
    /// Identity of the forward execution claim, when the route supplied one.
    pub claim_id: Option<String>,
    /// Identity of the prepared forward program, when available.
    pub program_id: Option<String>,
    /// Identity of the forward data snapshot, when available.
    pub data_snapshot_id: Option<String>,
    /// The forward estimand is a mean response (not a derivative or a contrast).
    pub mean_response: bool,
    /// The forward response is point identified (not an identified set or a class mixture).
    pub point_identified: bool,
    /// Coordinates per evaluated point (dose, or dose and horizon).
    pub dimension: usize,
    /// Evaluated points, row-major by point.
    pub points: Vec<Vec<f64>>,
    /// Mean response per evaluated point.
    pub mean: Vec<f64>,
    /// Support label per evaluated point.
    pub support: Vec<SupportStatus>,
    /// Whether `support` is per point or one surface-wide worst case.
    pub support_basis: SupportBasis,
    /// The forward route's interval, if it published one.
    pub interval: Option<ForwardInterval>,
    /// The forward route's declared assumptions, verbatim.
    pub assumptions: Vec<String>,
}

/// One caller-declared constraint on an action; the caller evaluates it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionConstraint {
    /// Constraint name.
    pub name: String,
    /// Whether the action satisfies it.
    pub satisfied: bool,
}

/// One enumerated action: a point on the forward grid with a cost and constraints.
#[derive(Clone, Debug, PartialEq)]
pub struct ActionSpec {
    /// Unique action label.
    pub label: String,
    /// Intervention coordinates, in the forward evaluation's coordinate order.
    pub point: Vec<f64>,
    /// Declared cost (caller units).
    pub cost: f64,
    /// Declared constraints.
    pub constraints: Vec<ActionConstraint>,
}

super::string_enum! {
    /// Classification of one action.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ActionStatus, lookup = parse {
        /// Evaluated, supported, within constraints, and the target is met.
        Feasible => "feasible",
        /// A constraint or budget is violated, or the evaluated target is missed.
        Infeasible => "infeasible",
        /// The forward route reports no empirical support (or no support evidence) here.
        Unsupported => "unsupported",
        /// The forward route did not produce a finite estimate for this action.
        Unevaluated => "unevaluated",
    }
}

super::string_enum! {
    /// Why an action received its [`ActionStatus`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ActionReason, lookup = parse {
        /// A declared constraint is violated.
        ConstraintViolated => "constraint_violated",
        /// The declared cost exceeds the budget.
        OverBudget => "over_budget",
        /// The action's point is not on the forward evaluation's grid.
        NotOnEvaluatedGrid => "not_on_evaluated_grid",
        /// The forward route reports the point outside empirical support.
        OutsideEmpiricalSupport => "outside_empirical_support",
        /// The forward route gave no support evidence for the point.
        MissingEvidence => "missing_evidence",
        /// The estimate reaches the target within the tolerance.
        MeetsTarget => "meets_target",
        /// The estimate misses the target by more than the tolerance.
        MissesTarget => "misses_target",
        /// The signed distance to the threshold overflowed.
        NumericalMarginOverflow => "numerical_margin_overflow",
        /// The forward estimate is not finite.
        NonFiniteEstimate => "non_finite_estimate",
    }
}

/// One action's result.
#[derive(Clone, Debug, PartialEq)]
pub struct ActionOutcome {
    /// Action label.
    pub label: String,
    /// Intervention coordinates.
    pub point: Vec<f64>,
    /// Declared cost.
    pub cost: f64,
    /// Classification.
    pub status: ActionStatus,
    /// Stable reason for the classification.
    pub reason: ActionReason,
    /// Names of the violated constraints, sorted.
    pub violated_constraints: Vec<String>,
    /// Forward point estimate, when finite and on the grid.
    pub estimate: Option<f64>,
    /// Signed distance to the goal side of the threshold (positive meets it).
    pub margin: Option<f64>,
    /// The margin is within the numerical tolerance of zero.
    pub within_tolerance: bool,
    /// Support label the forward route gave this point.
    pub support_status: Option<SupportStatus>,
    /// The forward interval at this point, as published.
    pub interval: Option<(f64, f64)>,
    /// The published interval lies on the feasible side; `None` without an
    /// interval or for an action that is not point-feasible.
    pub robustly_feasible: Option<bool>,
}

super::string_enum! {
    /// What the enumeration as a whole established.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum EnumeratedStatus, lookup = parse {
        /// At least one enumerated action is feasible.
        Reachable => "reachable",
        /// Every enumerated action is infeasible: the target is unreachable within the set.
        UnreachableWithinSet => "unreachable_within_set",
        /// No action is feasible but some are unsupported or unevaluated: unresolved.
        Undetermined => "undetermined",
    }
}

/// The forward interval's metadata, carried once on the report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntervalMeta {
    /// Pointwise or simultaneous.
    pub scope: IntervalScope,
    /// Confidence or credible.
    pub interpretation: IntervalInterpretation,
    /// The forward route's own level.
    pub level: f64,
}

/// The classified enumeration.
#[derive(Clone, Debug, PartialEq)]
pub struct InverseOutcomeReport {
    /// Threshold on `E[Y^do(a)]`.
    pub threshold: f64,
    /// Which side of the threshold is the goal.
    pub direction: TargetDirection,
    /// Numerical tolerance on the margin.
    pub tolerance: f64,
    /// Budget on action cost, if declared.
    pub budget: Option<f64>,
    /// Outcome name.
    pub outcome: String,
    /// Declared population label.
    pub population: String,
    /// Forward execution claim identity, when available.
    pub forward_claim_id: Option<String>,
    /// Forward prepared-program identity, when available.
    pub forward_program_id: Option<String>,
    /// Forward data-snapshot identity, when available.
    pub forward_data_snapshot_id: Option<String>,
    /// The forward route's assumptions, verbatim.
    pub assumptions: Vec<String>,
    /// Whether support labels are per point or a surface-wide worst case.
    pub support_basis: SupportBasis,
    /// The forward interval's metadata when it published one; `None` is point-only.
    pub interval: Option<IntervalMeta>,
    /// Every enumerated action, in the caller's order.
    pub outcomes: Vec<ActionOutcome>,
    /// Labels of feasible actions, sorted.
    pub feasible: Vec<String>,
    /// Labels of infeasible actions, sorted.
    pub infeasible: Vec<String>,
    /// Labels of unsupported actions, sorted.
    pub unsupported: Vec<String>,
    /// Labels of unevaluated actions, sorted.
    pub unevaluated: Vec<String>,
    /// Labels of the cheapest feasible actions (all ties), sorted.
    pub cheapest_feasible: Vec<String>,
    /// Labels of feasible actions whose published interval also clears the threshold, sorted.
    pub robustly_feasible: Vec<String>,
    /// What the enumeration established.
    pub enumerated: EnumeratedStatus,
    /// Order-invariant digest of every input.
    pub identity: String,
}

fn canonical_bits(value: f64) -> u64 {
    if value.to_bits() == (-0.0_f64).to_bits() { 0 } else { value.to_bits() }
}

fn point_key(point: &[f64]) -> Vec<u64> {
    point.iter().map(|value| canonical_bits(*value)).collect()
}

/// The report's field vocabulary over the shared canonical writer: reals enter with
/// `-0.0` folded onto `0.0`, flags as one word, optional reals as flag then value.
trait ReportFields {
    fn float(&mut self, value: f64) -> &mut Self;
    fn flag(&mut self, value: bool) -> &mut Self;
    fn optional(&mut self, value: Option<f64>) -> &mut Self;
    fn count(&mut self, value: usize) -> &mut Self;
}

impl ReportFields for CanonicalWriter {
    fn float(&mut self, value: f64) -> &mut Self {
        self.word(canonical_bits(value))
    }

    fn flag(&mut self, value: bool) -> &mut Self {
        self.word(u64::from(value))
    }

    fn optional(&mut self, value: Option<f64>) -> &mut Self {
        self.flag(value.is_some()).float(value.unwrap_or(0.0))
    }

    fn count(&mut self, value: usize) -> &mut Self {
        self.word(value as u64)
    }
}

fn identity(
    threshold: f64,
    direction: TargetDirection,
    forward: &ForwardEvaluation,
    actions: &[ActionSpec],
    budget: Option<f64>,
    tolerance: f64,
) -> String {
    let mut canon = CanonicalWriter::new("inverse_outcome.target_mean.v3");
    canon.float(threshold);
    canon.text(direction.as_str());
    canon.float(tolerance);
    canon.optional(budget);
    canon.text(&forward.outcome);
    canon.text(&forward.population);
    for value in [&forward.claim_id, &forward.program_id, &forward.data_snapshot_id] {
        canon.flag(value.is_some());
        if let Some(value) = value {
            canon.text(value);
        }
    }
    canon.flag(forward.mean_response);
    canon.flag(forward.point_identified);
    canon.count(forward.dimension);
    canon.text(forward.support_basis.as_str());
    // Each point is paired with its mean, support and interval bounds; duplicate points are
    // refused by validation.
    let rows: Vec<_> = (0..forward.points.len())
        .map(|row| {
            (
                point_key(&forward.points[row]),
                canonical_bits(forward.mean[row]),
                forward.support[row].as_str(),
                forward.interval.as_ref().map(|interval| {
                    (canonical_bits(interval.lower[row]), canonical_bits(interval.upper[row]))
                }),
            )
        })
        .collect();
    canon.sorted_set(rows, |canon, (point, mean, support, interval)| {
        // The dimension is framed above, so a point's coordinates follow without a count.
        canon.ordered_items_uncounted(point, |canon, bits| {
            canon.word(*bits);
        });
        canon.word(*mean).text(support);
        match interval {
            Some((lower, upper)) => {
                canon.flag(true).word(*lower).word(*upper);
            }
            None => {
                canon.flag(false);
            }
        }
    });
    match &forward.interval {
        Some(interval) => {
            canon.flag(true);
            canon.text(interval.scope.as_str());
            canon.text(interval.interpretation.as_str());
            canon.float(interval.level);
        }
        None => {
            canon.flag(false);
        }
    }
    canon.texts(&forward.assumptions);
    // Actions are keyed by their unique label and each action's constraints by their unique
    // name; validation refuses a repeat of either.
    let actions: Vec<_> = actions
        .iter()
        .map(|action| {
            (
                action.label.as_str(),
                point_key(&action.point),
                canonical_bits(action.cost),
                antecedent_core::canonical_order::set(
                    action
                        .constraints
                        .iter()
                        .map(|constraint| (constraint.name.as_str(), constraint.satisfied))
                        .collect(),
                ),
            )
        })
        .collect();
    canon.sorted_set(actions, |canon, (label, point, cost, constraints)| {
        canon.text(label).ordered_items(point, |canon, bits| {
            canon.word(*bits);
        });
        canon.word(*cost);
        canon.ordered_items(constraints, |canon, (name, satisfied)| {
            canon.text(name).flag(*satisfied);
        });
    });
    canon.finish_hex()
}

fn validate_forward(
    forward: &ForwardEvaluation,
) -> Result<BTreeMap<Vec<u64>, usize>, InverseOutcomeError> {
    if !forward.mean_response {
        return Err(route_not_supported_err(
            antecedent_core::reason_details::inverse::FORWARD_NOT_MEAN_RESPONSE,
            "the forward route's estimand is not a mean response a -> E[Y^do(a)] (a derivative, \
             contrast or other functional carries no target-mean reading)",
        ));
    }
    if !forward.point_identified {
        return Err(route_not_supported_err(
            antecedent_core::reason_details::inverse::FORWARD_NOT_POINT_IDENTIFIED,
            "the forward response is not point identified (an identified set, a class mixture or \
             an unidentified response has no single mean to compare with a threshold)",
        ));
    }
    let rows = forward.points.len();
    if !(1..=2).contains(&forward.dimension)
        || rows == 0
        || forward.mean.len() != rows
        || forward.support.len() != rows
    {
        return Err(invalid(
            antecedent_core::reason_details::inverse::INVALID_FORWARD,
            "the forward evaluation needs at least one point, one dose coordinate with an \
             optional horizon coordinate, and one mean and support label per point",
        ));
    }
    let mut index = BTreeMap::new();
    for (row, point) in forward.points.iter().enumerate() {
        if point.len() != forward.dimension || point.iter().any(|value| !value.is_finite()) {
            return Err(invalid(
                antecedent_core::reason_details::inverse::INVALID_FORWARD,
                "every forward point needs `dimension` finite coordinates",
            ));
        }
        if index.insert(point_key(point), row).is_some() {
            return Err(invalid(
                antecedent_core::reason_details::inverse::INVALID_FORWARD,
                "the forward evaluation repeats a point, so its mean is not a function of the action",
            ));
        }
    }
    if let Some(interval) = &forward.interval {
        let bounded = interval.lower.len() == rows
            && interval.upper.len() == rows
            && interval.level > 0.0
            && interval.level < 1.0
            && interval.lower.iter().zip(&interval.upper).all(|(lo, hi)| lo <= hi);
        if !bounded {
            return Err(invalid(
                antecedent_core::reason_details::inverse::INVALID_FORWARD,
                "the forward interval needs ordered, non-NaN endpoints per point and a level in (0, 1)",
            ));
        }
    }
    Ok(index)
}

fn validate_actions(actions: &[ActionSpec], dimension: usize) -> Result<(), InverseOutcomeError> {
    if actions.is_empty() {
        return Err(invalid(
            antecedent_core::reason_details::inverse::INVALID_ACTION,
            "the action grid is empty",
        ));
    }
    let mut labels = BTreeSet::new();
    let mut horizon = None;
    for action in actions {
        if action.label.trim().is_empty() || !labels.insert(action.label.as_str()) {
            return Err(invalid(
                antecedent_core::reason_details::inverse::INVALID_ACTION,
                "action labels must be non-empty and unique",
            ));
        }
        if action.point.len() != dimension || action.point.iter().any(|value| !value.is_finite()) {
            return Err(invalid(
                antecedent_core::reason_details::inverse::INVALID_ACTION,
                format!("action `{}` needs {dimension} finite coordinates", action.label),
            ));
        }
        if dimension == 2 {
            let current = canonical_bits(action.point[1]);
            if horizon.replace(current).is_some_and(|first| first != current) {
                return Err(invalid(
                    antecedent_core::reason_details::inverse::INVALID_ACTION,
                    "one inverse-outcome enumeration must use one fixed outcome horizon",
                ));
            }
        }
        if !action.cost.is_finite() || action.cost < 0.0 {
            return Err(invalid(
                antecedent_core::reason_details::inverse::INVALID_ACTION,
                format!("action `{}` needs a finite non-negative cost", action.label),
            ));
        }
        let mut names = BTreeSet::new();
        for constraint in &action.constraints {
            if constraint.name.trim().is_empty() || !names.insert(constraint.name.as_str()) {
                return Err(invalid(
                    antecedent_core::reason_details::inverse::INVALID_ACTION,
                    format!("action `{}` needs non-empty, distinct constraint names", action.label),
                ));
            }
        }
    }
    Ok(())
}

fn classify_action(
    action: &ActionSpec,
    row: Option<usize>,
    forward: &ForwardEvaluation,
    threshold: f64,
    direction: TargetDirection,
    budget: Option<f64>,
    tolerance: f64,
) -> ActionOutcome {
    let mut violated: Vec<String> = action
        .constraints
        .iter()
        .filter(|constraint| !constraint.satisfied)
        .map(|constraint| constraint.name.clone())
        .collect();
    violated.sort();
    let estimate = row.map(|r| forward.mean[r]).filter(|value| value.is_finite());
    let support_status = row.map(|r| forward.support[r]);
    let interval = match (&forward.interval, row) {
        (Some(published), Some(r)) => Some((published.lower[r], published.upper[r])),
        _ => None,
    };
    let signed = |value: f64| match direction {
        TargetDirection::AtLeast => value - threshold,
        TargetDirection::AtMost => threshold - value,
    };
    let margin = estimate.and_then(|value| {
        let gap = signed(value);
        gap.is_finite().then_some(gap)
    });
    let (status, reason) = if !violated.is_empty() {
        (ActionStatus::Infeasible, ActionReason::ConstraintViolated)
    } else if budget.is_some_and(|limit| action.cost > limit) {
        (ActionStatus::Infeasible, ActionReason::OverBudget)
    } else if row.is_none() {
        (ActionStatus::Unevaluated, ActionReason::NotOnEvaluatedGrid)
    } else if support_status == Some(SupportStatus::OutsideEmpiricalSupport) {
        (ActionStatus::Unsupported, ActionReason::OutsideEmpiricalSupport)
    } else if support_status == Some(SupportStatus::MissingEvidence) {
        (ActionStatus::Unsupported, ActionReason::MissingEvidence)
    } else if let Some(gap) = margin {
        if gap >= -tolerance {
            (ActionStatus::Feasible, ActionReason::MeetsTarget)
        } else {
            (ActionStatus::Infeasible, ActionReason::MissesTarget)
        }
    } else if estimate.is_some() {
        (ActionStatus::Unevaluated, ActionReason::NumericalMarginOverflow)
    } else {
        (ActionStatus::Unevaluated, ActionReason::NonFiniteEstimate)
    };
    let robustly_feasible = match (status, interval) {
        (ActionStatus::Feasible, Some((lower, upper))) => {
            let worst = match direction {
                TargetDirection::AtLeast => lower,
                TargetDirection::AtMost => upper,
            };
            Some(signed(worst) >= -tolerance)
        }
        _ => None,
    };
    ActionOutcome {
        label: action.label.clone(),
        point: action.point.clone(),
        cost: action.cost,
        status,
        reason,
        violated_constraints: violated,
        estimate,
        margin,
        within_tolerance: margin.is_some_and(|gap| gap.abs() <= tolerance),
        support_status,
        interval,
        robustly_feasible,
    }
}

fn labels_where(outcomes: &[ActionOutcome], keep: impl Fn(&ActionOutcome) -> bool) -> Vec<String> {
    let mut labels: Vec<String> =
        outcomes.iter().filter(|outcome| keep(outcome)).map(|o| o.label.clone()).collect();
    labels.sort();
    labels
}

/// Accepts only a target-mean query and a finite threshold, tolerance and budget, refusing every other target before inputs are read.
fn supported_target(
    query: &InverseQuery,
    tolerance: f64,
    budget: Option<f64>,
) -> Result<(f64, TargetDirection), InverseOutcomeError> {
    let (threshold, direction) = match *query {
        InverseQuery::TargetMean { threshold, direction } => (threshold, direction),
        InverseQuery::ChanceConstraint { .. } => {
            return Err(functional_unsupported(
                antecedent_core::reason_details::inverse::PROBABILITY_TARGET,
                "a mean response cannot establish a chance constraint P(Y^do(a) >= y) >= q; that \
                 needs a separately identified and calibrated interventional-distribution cell",
            ));
        }
        InverseQuery::Quantile { .. } => {
            return Err(functional_unsupported(
                antecedent_core::reason_details::inverse::QUANTILE_TARGET,
                "a target-quantile inverse query needs the interventional distribution and is \
                 not supported without a calibrated interventional-distribution cell",
            ));
        }
        InverseQuery::ObservationalScenarios => {
            return Err(functional_unsupported(
                antecedent_core::reason_details::inverse::OBSERVATIONAL_SCENARIOS,
                "observational scenarios compatible with an outcome (P(X | Y)) are not actions \
                 and are not supported; ask for feasible interventions instead",
            ));
        }
    };
    if !threshold.is_finite() {
        return Err(invalid(
            antecedent_core::reason_details::inverse::INVALID_TARGET,
            "the threshold must be finite",
        ));
    }
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(invalid(
            antecedent_core::reason_details::inverse::INVALID_TARGET,
            "the tolerance must be finite and non-negative",
        ));
    }
    if budget.is_some_and(|limit| !limit.is_finite() || limit < 0.0) {
        return Err(invalid(
            antecedent_core::reason_details::inverse::INVALID_TARGET,
            "the budget must be finite and non-negative",
        ));
    }
    Ok((threshold, direction))
}

/// Classify every enumerated action against a supported forward response.
///
/// `query` must be a target-mean query; the probability, quantile and
/// observational-scenario queries are refused before any input is read.
/// Cancellation is observed once per action and is never a verdict.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note names.
///
/// # Errors
/// A typed refusal for an unsupported query kind, an invalid target, action or
/// forward summary, an exceeded bound, or cancellation.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled FiniteActionInverse route (compile_inverse_outcome), which calls the same classification with the same inputs"
)]
pub fn classify_inverse_outcome(
    query: &InverseQuery,
    forward: &ForwardEvaluation,
    actions: &[ActionSpec],
    budget: Option<f64>,
    tolerance: f64,
    cancel: &CancellationToken,
) -> Result<InverseOutcomeReport, InverseOutcomeError> {
    classify(query, forward, actions, budget, tolerance, cancel)
}

/// The classification the compiled `FiniteActionInverse` route and the deprecated direct entry
/// both run.
fn classify(
    query: &InverseQuery,
    forward: &ForwardEvaluation,
    actions: &[ActionSpec],
    budget: Option<f64>,
    tolerance: f64,
    cancel: &CancellationToken,
) -> Result<InverseOutcomeReport, InverseOutcomeError> {
    let (threshold, direction) = supported_target(query, tolerance, budget)?;
    let index = validate_forward(forward)?;
    validate_actions(actions, forward.dimension)?;
    let mut outcomes = Vec::with_capacity(actions.len());
    for action in actions {
        if cancel.is_cancelled() {
            return Err(InverseOutcomeError {
                code: reason_code!("transport_budget_cancel"),
                detail: antecedent_core::reason_details::inverse::CANCELLED,
                message: "the enumeration was cancelled before every action was classified; no \
                          verdict is reported"
                    .to_owned(),
            });
        }
        let row = index.get(&point_key(&action.point)).copied();
        outcomes
            .push(classify_action(action, row, forward, threshold, direction, budget, tolerance));
    }
    let feasible = labels_where(&outcomes, |o| o.status == ActionStatus::Feasible);
    let infeasible = labels_where(&outcomes, |o| o.status == ActionStatus::Infeasible);
    let unsupported = labels_where(&outcomes, |o| o.status == ActionStatus::Unsupported);
    let unevaluated = labels_where(&outcomes, |o| o.status == ActionStatus::Unevaluated);
    let cheapest = outcomes
        .iter()
        .filter(|o| o.status == ActionStatus::Feasible)
        .map(|o| o.cost)
        .min_by(f64::total_cmp);
    let cheapest_feasible = labels_where(&outcomes, |o| {
        o.status == ActionStatus::Feasible
            && cheapest.is_some_and(|cost| o.cost.total_cmp(&cost).is_eq())
    });
    let robustly_feasible = labels_where(&outcomes, |o| o.robustly_feasible == Some(true));
    let enumerated = if !feasible.is_empty() {
        EnumeratedStatus::Reachable
    } else if unsupported.is_empty() && unevaluated.is_empty() {
        EnumeratedStatus::UnreachableWithinSet
    } else {
        EnumeratedStatus::Undetermined
    };
    Ok(InverseOutcomeReport {
        threshold,
        direction,
        tolerance,
        budget,
        outcome: forward.outcome.clone(),
        population: forward.population.clone(),
        forward_claim_id: forward.claim_id.clone(),
        forward_program_id: forward.program_id.clone(),
        forward_data_snapshot_id: forward.data_snapshot_id.clone(),
        assumptions: forward.assumptions.clone(),
        support_basis: forward.support_basis,
        interval: forward.interval.as_ref().map(|interval| IntervalMeta {
            scope: interval.scope,
            interpretation: interval.interpretation,
            level: interval.level,
        }),
        outcomes,
        feasible,
        infeasible,
        unsupported,
        unevaluated,
        cheapest_feasible,
        robustly_feasible,
        enumerated,
        identity: identity(threshold, direction, forward, actions, budget, tolerance),
    })
}

/// The identity of the declared inputs of an inverse-outcome query: the report identity of a
/// target-mean query, and the query itself for a kind the classification refuses.
fn question_identity(
    query: &InverseQuery,
    forward: &ForwardEvaluation,
    actions: &[ActionSpec],
    budget: Option<f64>,
    tolerance: f64,
) -> [u8; 32] {
    let mut canon = CanonicalWriter::new("antecedent.inverse_outcome.question.v1");
    match *query {
        InverseQuery::TargetMean { threshold, direction } => {
            canon
                .text("target_mean")
                .text(&identity(threshold, direction, forward, actions, budget, tolerance));
        }
        // Refused before any input is read; each variant by its tag and exact values.
        InverseQuery::ChanceConstraint { threshold, probability } => {
            canon.text("refused").text("chance_constraint").real(threshold).real(probability);
        }
        InverseQuery::Quantile { level, threshold } => {
            canon.text("refused").text("quantile").real(level).real(threshold);
        }
        InverseQuery::ObservationalScenarios => {
            canon.text("refused").text("observational_scenarios");
        }
    }
    canon.finish()
}

compiled_terminal! {
    /// A compiled finite-action inverse-outcome query over a supported forward response.
    #[derive(Clone, Debug)]
    CompiledInverseOutcome {
        query: InverseQuery,
        forward: ForwardEvaluation,
        actions: Vec<ActionSpec>,
        budget: Option<f64>,
        tolerance: f64,
    }
}

/// Compile the classification of every enumerated action in `actions` against the forward
/// response `forward` for `query`.
///
/// # Errors
/// `public_builder_reentry` inside a lowered dispatch.
pub fn compile_inverse_outcome(
    query: InverseQuery,
    forward: ForwardEvaluation,
    actions: Vec<ActionSpec>,
    budget: Option<f64>,
    tolerance: f64,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<CompiledInverseOutcome, crate::error::CausalError> {
    admit_compile(ctx)?;
    let question = question_identity(&query, &forward, &actions, budget, tolerance);
    let lowered = lower(TerminalSpec {
        cell: ProgramCell::FiniteActionInverse,
        plan_id: "supplied.inverse_outcome.v1",
        functional: FunctionalKind::PolicyValue,
        graph_class: "supplied_forward_response",
        question,
        evaluator: "inverse_outcome::classify_inverse_outcome",
        reading: Reading::Exact,
        role: EvidenceRole::ChainSource,
        composition: Composition::Single,
        decision: None,
        claim: Some(antecedent_contract::ClaimKind::Point),
    })?;
    Ok(CompiledInverseOutcome { lowered, query, forward, actions, budget, tolerance })
}

impl CompiledInverseOutcome {
    /// Classify every enumerated action. Cancellation of `ctx` is observed once per action and
    /// is never a verdict.
    ///
    /// # Errors
    /// The classification's own refusals, or the compiler's.
    pub fn execute(
        &self,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<InverseOutcomeReport, TerminalError<InverseOutcomeError>> {
        let (scoped, publication) = self.enter(ctx)?;
        publication.finish(
            classify(
                &self.query,
                &self.forward,
                &self.actions,
                self.budget,
                self.tolerance,
                &scoped.cancellation,
            )
            .map_err(TerminalError::Kernel),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Known structural law `E[Y | do(a)] = 1 + 2a` evaluated on a grid.
    fn linear_forward(grid: &[f64]) -> ForwardEvaluation {
        ForwardEvaluation {
            outcome: "y".into(),
            population: "source".into(),
            claim_id: None,
            program_id: None,
            data_snapshot_id: None,
            mean_response: true,
            point_identified: true,
            dimension: 1,
            points: grid.iter().map(|a| vec![*a]).collect(),
            mean: grid.iter().map(|a| 1.0 + 2.0 * a).collect(),
            support: vec![SupportStatus::Supported; grid.len()],
            support_basis: SupportBasis::SurfaceWorstCase,
            interval: None,
            assumptions: vec!["backdoor adjustment on z".into()],
        }
    }

    fn action(label: &str, dose: f64, cost: f64) -> ActionSpec {
        ActionSpec { label: label.into(), point: vec![dose], cost, constraints: Vec::new() }
    }

    fn grid_actions(grid: &[f64]) -> Vec<ActionSpec> {
        grid.iter().map(|a| action(&format!("dose_{a}"), *a, a.abs())).collect()
    }

    fn at_least(threshold: f64) -> InverseQuery {
        InverseQuery::TargetMean { threshold, direction: TargetDirection::AtLeast }
    }

    fn run(
        query: &InverseQuery,
        forward: &ForwardEvaluation,
        actions: &[ActionSpec],
    ) -> Result<InverseOutcomeReport, InverseOutcomeError> {
        classify(query, forward, actions, None, 1e-12, &CancellationToken::new())
    }

    fn status_of(report: &InverseOutcomeReport, label: &str) -> ActionStatus {
        report.outcomes.iter().find(|o| o.label == label).map(|o| o.status).unwrap()
    }

    type ForwardRows = BTreeMap<u64, (u64, u64, u64)>;
    type ActionRows = BTreeMap<String, (u64, u64, BTreeMap<String, bool>)>;

    fn paired_key(f: &ForwardEvaluation, actions: &[ActionSpec]) -> (ForwardRows, ActionRows) {
        let band = f.interval.as_ref().unwrap();
        let rows: BTreeMap<_, _> = (0..f.points.len())
            .map(|i| {
                (
                    f.points[i][0].to_bits(),
                    (f.mean[i].to_bits(), band.lower[i].to_bits(), band.upper[i].to_bits()),
                )
            })
            .collect();
        let actions: BTreeMap<_, _> = actions
            .iter()
            .map(|a| {
                (
                    a.label.clone(),
                    (
                        a.point[0].to_bits(),
                        a.cost.to_bits(),
                        a.constraints
                            .iter()
                            .map(|c| (c.name.clone(), c.satisfied))
                            .collect::<BTreeMap<_, _>>(),
                    ),
                )
            })
            .collect();
        (rows, actions)
    }

    #[test]
    fn identity_tracks_paired_forward_rows_and_action_roles() {
        // Independent scientific key: maps each dose to its own response and bounds,
        // and each action label to its dose and cost. This bounded fixture has no NaNs
        // or duplicate coordinates, and deliberately uses distinct responses and bounds.
        let values = [0.0, 1.0, 2.0];
        let mut forward = linear_forward(&values);
        forward.interval = Some(ForwardInterval {
            scope: IntervalScope::Pointwise,
            interpretation: IntervalInterpretation::Confidence,
            level: 0.9,
            lower: vec![0.5, 2.5, 4.5],
            upper: vec![1.5, 3.5, 5.5],
        });
        let mut actions = grid_actions(&values);
        actions[0].constraints = vec![
            ActionConstraint { name: "access".into(), satisfied: true },
            ActionConstraint { name: "capacity".into(), satisfied: false },
        ];
        let mut cases = Vec::new();
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    if a == b || a == c || b == c {
                        continue;
                    }
                    let order = [a, b, c];
                    let mut f = forward.clone();
                    f.points = order.iter().map(|&i| forward.points[i].clone()).collect();
                    f.mean = order.iter().map(|&i| forward.mean[i]).collect();
                    f.support = order.iter().map(|&i| forward.support[i]).collect();
                    let old = forward.interval.as_ref().unwrap();
                    let band = f.interval.as_mut().unwrap();
                    band.lower = order.iter().map(|&i| old.lower[i]).collect();
                    band.upper = order.iter().map(|&i| old.upper[i]).collect();
                    let mut a = order.iter().rev().map(|&i| actions[i].clone()).collect::<Vec<_>>();
                    for action in &mut a {
                        action.constraints.reverse();
                    }
                    cases.push((f, a));
                }
            }
        }
        let mut reassociated = forward.clone();
        reassociated.mean.swap(0, 1);
        cases.push((reassociated, actions.clone()));
        let mut moved_action = actions.clone();
        moved_action[0].cost = 0.5;
        cases.push((forward.clone(), moved_action));
        let mut moved_constraint = actions.clone();
        let constraint = moved_constraint[0].constraints.pop().unwrap();
        moved_constraint[1].constraints.push(constraint);
        cases.push((forward.clone(), moved_constraint));
        let mut moved_bounds = forward.clone();
        // Change bounds while keeping each interval valid.
        moved_bounds.interval.as_mut().unwrap().lower[0] = 0.25;
        moved_bounds.interval.as_mut().unwrap().lower[1] = 2.25;
        cases.push((moved_bounds, actions.clone()));

        for (f, a) in &cases {
            assert!(run(&at_least(3.0), f, a).is_ok());
        }
        for (f, a) in &cases {
            for (g, b) in &cases {
                assert_eq!(
                    identity(3.0, TargetDirection::AtLeast, f, a, None, 1e-12)
                        == identity(3.0, TargetDirection::AtLeast, g, b, None, 1e-12),
                    paired_key(f, a) == paired_key(g, b)
                );
            }
        }
        let mut duplicate = forward.clone();
        duplicate.points[1] = duplicate.points[0].clone();
        assert!(run(&at_least(3.0), &duplicate, &actions).is_err());
        let mut duplicate_action = actions.clone();
        duplicate_action[1].label = duplicate_action[0].label.clone();
        assert!(run(&at_least(3.0), &forward, &duplicate_action).is_err());
        let mut duplicate_constraint = actions.clone();
        let repeated_constraint = duplicate_constraint[0].constraints[0].clone();
        duplicate_constraint[0].constraints.push(repeated_constraint);
        assert!(run(&at_least(3.0), &forward, &duplicate_constraint).is_err());
    }

    const GRID: [f64; 5] = [0.0, 0.5, 1.0, 1.5, 2.0];

    #[test]
    fn forward_inverse_round_trip_matches_the_analytic_inverse() {
        crate::evidence_unit!("capability", "propagation_chain.finite_action_inverse");
        let classify = |query: &InverseQuery| {
            let ctx = antecedent_core::ExecutionContext::for_tests(1);
            let forward = linear_forward(&GRID);
            let actions = grid_actions(&GRID);
            compile_inverse_outcome(*query, forward, actions, None, 1e-12, &ctx)
                .unwrap()
                .execute(&ctx)
                .unwrap()
        };
        // E[Y | do(a)] = 1 + 2a >= 3 holds exactly when a >= (3 - 1) / 2 = 1.
        let report = classify(&at_least(3.0));
        for dose in GRID {
            let expected = if dose >= (3.0 - 1.0) / 2.0 {
                ActionStatus::Feasible
            } else {
                ActionStatus::Infeasible
            };
            assert_eq!(status_of(&report, &format!("dose_{dose}")), expected, "dose {dose}");
        }
        assert_eq!(report.enumerated, EnumeratedStatus::Reachable);
        // The boundary action sits exactly on the threshold and is within tolerance.
        let boundary = report.outcomes.iter().find(|o| o.label == "dose_1").unwrap();
        assert!(boundary.within_tolerance);
        assert_eq!(boundary.reason, ActionReason::MeetsTarget);
        // An upper-side goal inverts the set: 1 + 2a <= 3 holds for a <= 1.
        let upper = InverseQuery::TargetMean { threshold: 3.0, direction: TargetDirection::AtMost };
        let report = classify(&upper);
        assert_eq!(report.feasible, vec!["dose_0", "dose_0.5", "dose_1"]);
    }

    #[test]
    fn several_feasible_actions_report_every_one_and_every_cost_tie() {
        let mut actions = grid_actions(&GRID);
        actions[3].cost = 1.0; // dose 1.5 now costs the same as dose 1.0
        let report = run(&at_least(3.0), &linear_forward(&GRID), &actions).unwrap();
        assert_eq!(report.feasible, vec!["dose_1", "dose_1.5", "dose_2"]);
        assert_eq!(report.cheapest_feasible, vec!["dose_1", "dose_1.5"]);
        assert_eq!(report.infeasible, vec!["dose_0", "dose_0.5"]);
    }

    #[test]
    fn an_unreachable_target_is_unreachable_only_within_the_enumerated_set() {
        let report = run(&at_least(100.0), &linear_forward(&GRID), &grid_actions(&GRID)).unwrap();
        assert!(report.feasible.is_empty());
        assert_eq!(report.enumerated, EnumeratedStatus::UnreachableWithinSet);
        assert!(report.cheapest_feasible.is_empty());
        assert!(report.outcomes.iter().all(|o| o.reason == ActionReason::MissesTarget));
    }

    #[test]
    fn unsupported_actions_are_not_classified_by_their_estimate() {
        let forward = linear_forward(&GRID);
        let mut outside = forward.clone();
        outside.support_basis = SupportBasis::PerPoint;
        outside.support[4] = SupportStatus::OutsideEmpiricalSupport;
        let dose_two = classify_action(
            &action("dose_2", 2.0, 2.0),
            Some(4),
            &outside,
            3.0,
            TargetDirection::AtLeast,
            None,
            1e-12,
        );
        assert_eq!(dose_two.status, ActionStatus::Unsupported);
        assert_eq!(dose_two.reason, ActionReason::OutsideEmpiricalSupport);
        assert!(dose_two.estimate.is_some_and(|value| value >= 3.0));
        let mut missing = forward.clone();
        missing.support_basis = SupportBasis::PerPoint;
        missing.support[3] = SupportStatus::MissingEvidence;
        let dose_missing = classify_action(
            &action("dose_1.5", 1.5, 1.5),
            Some(3),
            &missing,
            3.0,
            TargetDirection::AtLeast,
            None,
            1e-12,
        );
        assert_eq!(dose_missing.status, ActionStatus::Unsupported);
        assert_eq!(dose_missing.reason, ActionReason::MissingEvidence);
        let mut extrapolative = forward.clone();
        extrapolative.support_basis = SupportBasis::PerPoint;
        extrapolative.support[2] = SupportStatus::Extrapolative;
        let retained = classify_action(
            &action("dose_1", 1.0, 1.0),
            Some(2),
            &extrapolative,
            3.0,
            TargetDirection::AtLeast,
            None,
            1e-12,
        );
        assert_eq!(retained.status, ActionStatus::Feasible);
        assert_eq!(retained.support_status, Some(SupportStatus::Extrapolative));
        let mut non_finite = forward.clone();
        non_finite.mean[2] = f64::NAN;
        let refused = classify_action(
            &action("dose_1", 1.0, 1.0),
            Some(2),
            &non_finite,
            3.0,
            TargetDirection::AtLeast,
            None,
            1e-12,
        );
        assert_eq!(refused.status, ActionStatus::Unevaluated);
        assert_eq!(refused.reason, ActionReason::NonFiniteEstimate);
        let mut scaled = forward.clone();
        for value in &mut scaled.mean {
            *value *= 4.0;
        }
        let scaled_hit = classify_action(
            &action("dose_1", 1.0, 1.0),
            Some(2),
            &scaled,
            12.0,
            TargetDirection::AtLeast,
            None,
            1e-12,
        );
        assert_eq!(scaled_hit.status, ActionStatus::Feasible);
        let scaled_miss = classify_action(
            &action("dose_0", 0.0, 0.0),
            Some(0),
            &scaled,
            12.0,
            TargetDirection::AtLeast,
            None,
            1e-12,
        );
        assert_eq!(scaled_miss.status, ActionStatus::Infeasible);
        assert_eq!(scaled_miss.reason, ActionReason::MissesTarget);
        let mut forward = linear_forward(&GRID);
        forward.support_basis = SupportBasis::PerPoint;
        forward.support[4] = SupportStatus::OutsideEmpiricalSupport;
        forward.support[3] = SupportStatus::MissingEvidence;
        forward.support[2] = SupportStatus::Extrapolative;
        let report = run(&at_least(3.0), &forward, &grid_actions(&GRID)).unwrap();
        assert_eq!(status_of(&report, "dose_2"), ActionStatus::Unsupported);
        assert_eq!(status_of(&report, "dose_1.5"), ActionStatus::Unsupported);
        // Extrapolative support is reported, not hidden, and does not block a verdict.
        let extrapolated = report.outcomes.iter().find(|o| o.label == "dose_1").unwrap();
        assert_eq!(extrapolated.status, ActionStatus::Feasible);
        assert_eq!(extrapolated.support_status, Some(SupportStatus::Extrapolative));
        assert_eq!(report.unsupported, vec!["dose_1.5", "dose_2"]);
        // With nothing feasible, unsupported actions leave the answer undetermined.
        let report = run(&at_least(3.0), &forward, &grid_actions(&[1.5, 2.0])).unwrap();
        assert_eq!(report.enumerated, EnumeratedStatus::Undetermined);
    }

    #[test]
    fn an_action_off_the_evaluated_grid_is_unevaluated_not_interpolated() {
        let forward = linear_forward(&[0.0, 1.0, 2.0]);
        let mut actions = grid_actions(&[0.0, 1.0, 2.0]);
        actions.push(action("between", 1.25, 1.25));
        actions.push(action("beyond", 9.0, 9.0));
        let report = run(&at_least(3.0), &forward, &actions).unwrap();
        assert_eq!(report.unevaluated, vec!["between", "beyond"]);
        assert_eq!(report.feasible, vec!["dose_1", "dose_2"]);
        assert_eq!(report.enumerated, EnumeratedStatus::Reachable);
        let missed = report.outcomes.iter().find(|o| o.label == "between").unwrap();
        assert_eq!((missed.reason, missed.estimate), (ActionReason::NotOnEvaluatedGrid, None));
        // Without any feasible action the missing evaluations keep the answer open.
        let report = run(&at_least(100.0), &forward, &actions).unwrap();
        assert_eq!(report.enumerated, EnumeratedStatus::Undetermined);
        // A non-finite forward estimate is unevaluated too.
        let mut forward = linear_forward(&[0.0, 1.0]);
        forward.mean[1] = f64::NAN;
        let report = run(&at_least(0.0), &forward, &grid_actions(&[0.0, 1.0])).unwrap();
        assert_eq!(report.unevaluated, vec!["dose_1"]);
    }

    #[test]
    fn constraints_and_budget_make_an_action_infeasible_before_its_estimate_matters() {
        let mut actions = grid_actions(&GRID);
        actions[4].constraints = vec![
            ActionConstraint { name: "regulatory_cap".into(), satisfied: false },
            ActionConstraint { name: "available".into(), satisfied: true },
        ];
        let report = classify(
            &at_least(3.0),
            &linear_forward(&GRID),
            &actions,
            Some(1.2),
            1e-12,
            &CancellationToken::new(),
        )
        .unwrap();
        let capped = report.outcomes.iter().find(|o| o.label == "dose_2").unwrap();
        assert_eq!(capped.reason, ActionReason::ConstraintViolated);
        assert_eq!(capped.violated_constraints, vec!["regulatory_cap"]);
        // Dose 1.5 meets the target (1 + 3 = 4) but costs 1.5 > the 1.2 budget.
        let costly = report.outcomes.iter().find(|o| o.label == "dose_1.5").unwrap();
        assert_eq!(
            (costly.status, costly.reason),
            (ActionStatus::Infeasible, ActionReason::OverBudget)
        );
        assert_eq!(report.feasible, vec!["dose_1"]);
    }

    #[test]
    fn site_inverse_report_retains_verbatim_assumption_sequence() {
        let actions = grid_actions(&GRID);
        let mut cases = Vec::new();
        for length in 0..=3 {
            for bits in 0..(1 << length) {
                let declarations: Vec<String> = (0..length)
                    .map(|i| if bits & (1 << i) == 0 { "exchangeability" } else { "positivity" })
                    .map(String::from)
                    .collect();
                let mut forward = linear_forward(&GRID);
                forward.assumptions.clone_from(&declarations);
                let report = run(&at_least(3.0), &forward, &actions).unwrap();
                assert_eq!(report.assumptions, declarations);
                cases.push((declarations, report));
            }
        }
        for (left, a) in &cases {
            for (right, b) in &cases {
                assert_eq!(a.feasible, b.feasible);
                assert_eq!(a.identity == b.identity, left == right);
            }
        }
    }

    #[test]
    fn a_changed_assumption_or_forward_response_changes_the_identity_and_the_verdict() {
        let base = run(&at_least(3.0), &linear_forward(&GRID), &grid_actions(&GRID)).unwrap();
        let mut other = linear_forward(&GRID);
        other.assumptions.push("no unmeasured confounding of t and y".into());
        let reassumed = run(&at_least(3.0), &other, &grid_actions(&GRID)).unwrap();
        assert_eq!(base.feasible, reassumed.feasible);
        assert_ne!(base.identity, reassumed.identity);
        // A different adjustment gives a different forward law (here 0.5 + 2a); the
        // boundary action leaves the feasible set.
        let mut shifted = linear_forward(&GRID);
        shifted.mean = GRID.iter().map(|a| 0.5 + 2.0 * a).collect();
        let shifted = run(&at_least(3.0), &shifted, &grid_actions(&GRID)).unwrap();
        assert_eq!(shifted.feasible, vec!["dose_1.5", "dose_2"]);
        assert_ne!(base.identity, shifted.identity);
        let moved = run(&at_least(3.5), &linear_forward(&GRID), &grid_actions(&GRID)).unwrap();
        assert_ne!(base.identity, moved.identity);
    }

    #[test]
    fn action_and_forward_row_order_never_change_a_result_or_the_identity() {
        let forward = linear_forward(&GRID);
        let actions = grid_actions(&GRID);
        let base = run(&at_least(3.0), &forward, &actions).unwrap();
        let mut reversed_actions = actions.clone();
        reversed_actions.reverse();
        let mut reversed_forward = forward.clone();
        reversed_forward.points.reverse();
        reversed_forward.mean.reverse();
        reversed_forward.support.reverse();
        let permuted = run(&at_least(3.0), &reversed_forward, &reversed_actions).unwrap();
        assert_eq!(base.identity, permuted.identity);
        assert_eq!(
            (&base.feasible, &base.infeasible, &base.cheapest_feasible, base.enumerated),
            (
                &permuted.feasible,
                &permuted.infeasible,
                &permuted.cheapest_feasible,
                permuted.enumerated
            )
        );
        for outcome in &base.outcomes {
            let twin = permuted.outcomes.iter().find(|o| o.label == outcome.label).unwrap();
            assert_eq!(outcome, twin);
        }
        // Signed zero is one coordinate: -0.0 and 0.0 name the same action.
        let mut zero = actions;
        zero[0].point = vec![-0.0];
        let signed = run(&at_least(3.0), &forward, &zero).unwrap();
        assert_eq!(base.identity, signed.identity);
        assert_eq!(status_of(&signed, "dose_0"), ActionStatus::Infeasible);
    }

    #[test]
    fn a_published_interval_adds_only_a_robustly_feasible_flag() {
        let mut forward = linear_forward(&GRID);
        // A pointwise band of half-width 0.5 around the mean.
        forward.interval = Some(ForwardInterval {
            scope: IntervalScope::Pointwise,
            interpretation: IntervalInterpretation::Confidence,
            level: 0.9,
            lower: forward.mean.iter().map(|m| m - 0.5).collect(),
            upper: forward.mean.iter().map(|m| m + 0.5).collect(),
        });
        let report = run(&at_least(3.0), &forward, &grid_actions(&GRID)).unwrap();
        // Point classification is unchanged by the interval.
        let point_only = run(&at_least(3.0), &linear_forward(&GRID), &grid_actions(&GRID)).unwrap();
        assert_eq!(report.feasible, point_only.feasible);
        // Robust means the lower endpoint 1 + 2a - 0.5 clears 3, i.e. a >= 1.25: doses 1.5 and 2.
        assert_eq!(report.robustly_feasible, vec!["dose_1.5", "dose_2"]);
        let boundary = report.outcomes.iter().find(|o| o.label == "dose_1").unwrap();
        assert_eq!(boundary.robustly_feasible, Some(false));
        assert_eq!(boundary.interval, Some((2.5, 3.5)));
        let infeasible = report.outcomes.iter().find(|o| o.label == "dose_0").unwrap();
        assert_eq!(infeasible.robustly_feasible, None);
        let meta = report.interval.unwrap();
        assert_eq!(
            (meta.scope, meta.interpretation, meta.level),
            (IntervalScope::Pointwise, IntervalInterpretation::Confidence, 0.9)
        );
        // With no interval the flag is absent everywhere, never false.
        assert!(point_only.interval.is_none());
        assert!(point_only.outcomes.iter().all(|o| o.robustly_feasible.is_none()));
        // An at-most goal reads the upper endpoint.
        let upper = InverseQuery::TargetMean { threshold: 3.0, direction: TargetDirection::AtMost };
        let report = run(&upper, &forward, &grid_actions(&GRID)).unwrap();
        assert_eq!(report.robustly_feasible, vec!["dose_0", "dose_0.5"]);
    }

    #[test]
    fn probability_quantile_and_observational_queries_are_typed_refusals() {
        let forward = linear_forward(&GRID);
        let actions = grid_actions(&GRID);
        for (query, detail, code) in [
            (
                InverseQuery::ChanceConstraint { threshold: 3.0, probability: 0.9 },
                antecedent_core::reason_details::inverse::PROBABILITY_TARGET,
                "inverse_functional_unsupported",
            ),
            (
                InverseQuery::Quantile { level: 0.9, threshold: 3.0 },
                antecedent_core::reason_details::inverse::QUANTILE_TARGET,
                "inverse_functional_unsupported",
            ),
            (
                InverseQuery::ObservationalScenarios,
                antecedent_core::reason_details::inverse::OBSERVATIONAL_SCENARIOS,
                "inverse_functional_unsupported",
            ),
        ] {
            let refusal = run(&query, &forward, &actions).unwrap_err();
            assert_eq!((refusal.detail, refusal.code), (detail, code));
        }
        // They refuse before reading inputs, so a malformed forward does not mask them.
        let mut broken = forward;
        broken.points.clear();
        let refusal =
            run(&InverseQuery::ChanceConstraint { threshold: 0.0, probability: 0.5 }, &broken, &[])
                .unwrap_err();
        assert_eq!(refusal.detail, antecedent_core::reason_details::inverse::PROBABILITY_TARGET);
    }

    #[test]
    fn a_forward_route_that_is_not_a_point_identified_mean_is_refused() {
        let mut derivative = linear_forward(&GRID);
        derivative.mean_response = false;
        let refusal = run(&at_least(3.0), &derivative, &grid_actions(&GRID)).unwrap_err();
        assert_eq!(
            (refusal.detail, refusal.code),
            (
                antecedent_core::reason_details::inverse::FORWARD_NOT_MEAN_RESPONSE,
                "route_not_supported"
            )
        );
        let mut set = linear_forward(&GRID);
        set.point_identified = false;
        let refusal = run(&at_least(3.0), &set, &grid_actions(&GRID)).unwrap_err();
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::inverse::FORWARD_NOT_POINT_IDENTIFIED
        );
    }

    #[test]
    fn malformed_inputs_are_invalid_arguments_not_classifications() {
        let forward = linear_forward(&GRID);
        let actions = grid_actions(&GRID);
        let detail = |result: Result<InverseOutcomeReport, InverseOutcomeError>| {
            let error = result.unwrap_err();
            assert_eq!(error.code, "invalid_argument", "{error}");
            error.detail
        };
        assert_eq!(
            detail(run(&at_least(f64::NAN), &forward, &actions)),
            antecedent_core::reason_details::inverse::INVALID_TARGET
        );
        let negative =
            classify(&at_least(1.0), &forward, &actions, None, -1.0, &CancellationToken::new());
        assert_eq!(detail(negative), antecedent_core::reason_details::inverse::INVALID_TARGET);
        assert_eq!(
            detail(run(&at_least(1.0), &forward, &[])),
            antecedent_core::reason_details::inverse::INVALID_ACTION
        );
        let mut duplicate = actions.clone();
        duplicate[1].label = duplicate[0].label.clone();
        assert_eq!(
            detail(run(&at_least(1.0), &forward, &duplicate)),
            antecedent_core::reason_details::inverse::INVALID_ACTION
        );
        let mut wrong_dimension = actions.clone();
        wrong_dimension[0].point = vec![0.0, 1.0];
        assert_eq!(
            detail(run(&at_least(1.0), &forward, &wrong_dimension)),
            antecedent_core::reason_details::inverse::INVALID_ACTION
        );
        let mut priced = actions.clone();
        priced[0].cost = f64::NAN;
        assert_eq!(
            detail(run(&at_least(1.0), &forward, &priced)),
            antecedent_core::reason_details::inverse::INVALID_ACTION
        );
        let mut repeated = forward.clone();
        repeated.points[1] = repeated.points[0].clone();
        assert_eq!(
            detail(run(&at_least(1.0), &repeated, &actions)),
            antecedent_core::reason_details::inverse::INVALID_FORWARD
        );
        let mut backwards = forward;
        backwards.interval = Some(ForwardInterval {
            scope: IntervalScope::Pointwise,
            interpretation: IntervalInterpretation::Credible,
            level: 0.95,
            lower: vec![1.0; GRID.len()],
            upper: vec![0.0; GRID.len()],
        });
        assert_eq!(
            detail(run(&at_least(1.0), &backwards, &actions)),
            antecedent_core::reason_details::inverse::INVALID_FORWARD
        );
    }

    #[test]
    fn string_enums_round_trip_through_every_conversion() {
        for &reason in ActionReason::ALL {
            assert_eq!(ActionReason::parse(reason.as_str()), Some(reason));
            assert_eq!(reason.to_string().parse::<ActionReason>().unwrap(), reason);
        }
        assert_eq!(TargetDirection::parse("at_least"), Some(TargetDirection::AtLeast));
        assert_eq!("simultaneous".parse::<IntervalScope>().unwrap(), IntervalScope::Simultaneous);
        assert_eq!(SupportBasis::parse("pointwise"), None);
        let refusal = "pointwise".parse::<SupportBasis>().unwrap_err().to_string();
        assert!(refusal.contains("per_point|surface_worst_case"), "{refusal}");
    }

    #[test]
    fn a_large_grid_is_classified_without_a_count_cap_and_cancellation_is_never_a_verdict() {
        let forward = linear_forward(&GRID);
        let many: Vec<ActionSpec> =
            (0..10_000).map(|i| action(&format!("a{i}"), 0.0, 0.0)).collect();
        let report = run(&at_least(1.0), &forward, &many).unwrap();
        assert_eq!(report.outcomes.len(), 10_000);
        let token = CancellationToken::cancel_after_checks(2);
        let refusal = classify(&at_least(3.0), &forward, &grid_actions(&GRID), None, 0.0, &token)
            .unwrap_err();
        assert_eq!(
            (refusal.detail, refusal.code),
            (antecedent_core::reason_details::inverse::CANCELLED, "transport_budget_cancel")
        );
    }

    #[test]
    fn a_report_is_a_pure_function_of_its_inputs() {
        let forward = linear_forward(&GRID);
        let actions = grid_actions(&GRID);
        let first = run(&at_least(3.0), &forward, &actions).unwrap();
        let again = run(&at_least(3.0), &forward, &actions).unwrap();
        assert_eq!(first, again);
        assert_eq!(first.identity.len(), 64);
        // Editing one cost, one constraint or one support label is a different input.
        let mut costlier = actions.clone();
        costlier[2].cost += 1.0;
        assert_ne!(first.identity, run(&at_least(3.0), &forward, &costlier).unwrap().identity);
        let mut constrained = actions;
        constrained[2].constraints.push(ActionConstraint { name: "c".into(), satisfied: true });
        assert_ne!(first.identity, run(&at_least(3.0), &forward, &constrained).unwrap().identity);
        let mut weaker = forward;
        weaker.support[0] = SupportStatus::WeakOverlap;
        assert_ne!(
            first.identity,
            run(&at_least(3.0), &weaker, &grid_actions(&GRID)).unwrap().identity
        );
    }

    #[test]
    fn forward_execution_identity_is_bound_to_the_inverse_report() {
        let mut forward = linear_forward(&GRID);
        forward.claim_id = Some("claim-a".into());
        forward.program_id = Some("program-a".into());
        forward.data_snapshot_id = Some("snapshot-a".into());
        let actions = grid_actions(&GRID);
        let report = run(&at_least(3.0), &forward, &actions).unwrap();
        assert_eq!(report.forward_claim_id.as_deref(), Some("claim-a"));
        assert_eq!(report.forward_program_id.as_deref(), Some("program-a"));
        assert_eq!(report.forward_data_snapshot_id.as_deref(), Some("snapshot-a"));
        for changed in ["claim", "program", "snapshot"] {
            let mut other = forward.clone();
            match changed {
                "claim" => other.claim_id = Some("claim-b".into()),
                "program" => other.program_id = Some("program-b".into()),
                _ => other.data_snapshot_id = Some("snapshot-b".into()),
            }
            assert_ne!(report.identity, run(&at_least(3.0), &other, &actions).unwrap().identity);
        }
    }

    #[test]
    fn finite_inputs_with_an_unrepresentable_margin_are_not_classified() {
        let mut forward = linear_forward(&[0.0]);
        forward.mean[0] = f64::MAX;
        let report = run(&at_least(-f64::MAX), &forward, &[action("a", 0.0, 0.0)]).unwrap();
        let outcome = &report.outcomes[0];
        assert_eq!(outcome.status, ActionStatus::Unevaluated);
        assert_eq!(outcome.reason, ActionReason::NumericalMarginOverflow);
        assert_eq!(outcome.estimate, Some(f64::MAX));
        assert_eq!(outcome.margin, None);
        assert_eq!(report.enumerated, EnumeratedStatus::Undetermined);
    }

    #[test]
    fn one_enumeration_cannot_choose_between_outcome_horizons() {
        let mut forward = linear_forward(&[0.0, 1.0]);
        forward.dimension = 2;
        forward.points = vec![vec![0.0, 1.0], vec![1.0, 2.0]];
        let actions = [
            ActionSpec { point: vec![0.0, 1.0], ..action("early", 0.0, 0.0) },
            ActionSpec { point: vec![1.0, 2.0], ..action("late", 1.0, 0.0) },
        ];
        let error = run(&at_least(2.0), &forward, &actions).unwrap_err();
        assert_eq!(
            (error.code, error.detail),
            ("invalid_argument", antecedent_core::reason_details::inverse::INVALID_ACTION)
        );
        assert!(error.message.contains("one fixed outcome horizon"));
    }
}
